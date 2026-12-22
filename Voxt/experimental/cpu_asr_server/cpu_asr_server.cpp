// Minimal standalone cross-platform Pure-CPU ASR + Selective Silero VAD HTTP/SSE server
// Compatible with Voxt internal/omni subprocess protocol (--supervised, /health, /v1/audio/transcriptions, /v1/vad/speech_timestamps).

#include "sherpa-onnx/c-api/c-api.h"
#include "postprocess.hpp"
#include "zipformer_ort.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <process.h>
using sock_t = SOCKET;
static constexpr sock_t kInvalidSock = INVALID_SOCKET;
inline int GetPid() { return _getpid(); }
inline void CloseSock(sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static constexpr sock_t kInvalidSock = -1;
inline int GetPid() { return static_cast<int>(getpid()); }
inline void CloseSock(sock_t s) { if (s >= 0) close(s); }
#endif

namespace fs = std::filesystem;

namespace {

std::string JsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

std::string LowerAscii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool EndsWith(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool Contains(const std::string& s, const std::string& sub) {
  return s.find(sub) != std::string::npos;
}

std::string FindModelFile(const fs::path& dir, const std::string& role, bool prefer_int8) {
  if (!fs::exists(dir) || !fs::is_directory(dir)) return "";
  std::vector<std::string> matches;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    std::string name = entry.path().filename().string();
    std::string low = LowerAscii(name);
    if (!EndsWith(low, ".onnx")) continue;
    if (Contains(low, role)) matches.push_back(entry.path().string());
  }
  if (matches.empty()) return "";
  std::sort(matches.begin(), matches.end());
  for (const auto& m : matches) {
    bool is_int8 = Contains(LowerAscii(fs::path(m).filename().string()), ".int8.");
    if (prefer_int8 == is_int8) return m;
  }
  return matches.front();
}

struct WavDecodeResult {
  std::vector<float> samples_16k;
};

uint16_t ReadLE16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
uint32_t ReadLE32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

WavDecodeResult DecodeWav(const std::string& bytes) {
  if (bytes.size() < 44 || bytes.compare(0, 4, "RIFF") != 0 || bytes.compare(8, 4, "WAVE") != 0) {
    throw std::invalid_argument("invalid WAV header");
  }
  const uint8_t* data = reinterpret_cast<const uint8_t*>(bytes.data());
  size_t pos = 12;
  uint16_t fmt = 0, ch = 0, bits = 0;
  uint32_t sr = 0;
  bool has_fmt = false;
  size_t data_off = 0, data_len = 0;
  while (pos + 8 <= bytes.size()) {
    std::string id(reinterpret_cast<const char*>(data + pos), 4);
    uint32_t sz = ReadLE32(data + pos + 4);
    pos += 8;
    size_t avail = std::min<size_t>(sz, bytes.size() - pos);
    if (id == "fmt " && avail >= 16) {
      fmt = ReadLE16(data + pos);
      ch = ReadLE16(data + pos + 2);
      sr = ReadLE32(data + pos + 4);
      bits = ReadLE16(data + pos + 14);
      has_fmt = true;
    } else if (id == "data") {
      data_off = pos;
      data_len = avail;
      break;
    }
    pos += sz + (sz & 1U);
  }
  if (!has_fmt || data_off == 0 || ch == 0 || sr == 0) {
    throw std::invalid_argument("missing fmt/data chunk in WAV");
  }
  size_t bytes_per_sample = bits / 8;
  if (bytes_per_sample == 0 || (fmt != 1 && fmt != 3)) {
    throw std::invalid_argument("unsupported WAV sample encoding");
  }
  size_t frame_bytes = ch * bytes_per_sample;
  size_t frames = data_len / frame_bytes;
  std::vector<float> mono(frames, 0.0f);
  const uint8_t* p = data + data_off;
  for (size_t i = 0; i < frames; ++i) {
    double acc = 0.0;
    for (uint16_t c = 0; c < ch; ++c) {
      const uint8_t* s = p + i * frame_bytes + c * bytes_per_sample;
      if (fmt == 1 && bits == 16) {
        int16_t v = static_cast<int16_t>(ReadLE16(s));
        acc += static_cast<double>(v) / 32768.0;
      } else if (fmt == 3 && bits == 32) {
        uint32_t u = ReadLE32(s);
        float fv = 0.0f;
        std::memcpy(&fv, &u, 4);
        acc += static_cast<double>(fv);
      } else {
        throw std::invalid_argument("only PCM16 and IEEE float32 WAV are supported");
      }
    }
    mono[i] = static_cast<float>(acc / ch);
  }
  if (sr == 16000) return {std::move(mono)};
  // Linear resample to 16 kHz if caller sent another sample rate
  size_t out_n = static_cast<size_t>(std::llround(static_cast<double>(frames) * 16000.0 / sr));
  std::vector<float> out(out_n, 0.0f);
  for (size_t i = 0; i < out_n; ++i) {
    double src = static_cast<double>(i) * sr / 16000.0;
    size_t i0 = static_cast<size_t>(src);
    size_t i1 = std::min(i0 + 1, frames - 1);
    float f = static_cast<float>(src - i0);
    out[i] = mono[i0] * (1.0f - f) + mono[i1] * f;
  }
  return {std::move(out)};
}

struct ServerConfig {
  std::string host = "127.0.0.1";
  int port = 0;
  std::string model_dir;
  std::string model_kind = "auto";  // auto | transducer | funasr_nano
  std::string model_name;
  std::string vad_model;
  std::string encoder;
  std::string decoder;
  std::string joiner;
  std::string encoder_adaptor;
  std::string llm;
  std::string embedding;
  std::string tokenizer;
  std::string tokens;
  int threads = 4;
  int workers = 1;
  int chunk_threads = 0;  // if > 0 with workers > 1: 1 primary recognizer (threads) + `workers` chunk recognizers (chunk_threads)
  std::string decoding_method = "greedy_search";
  int max_active_paths = 4;
  std::string hotwords_file;
  float hotwords_score = 1.5f;
  float vad_threshold = 0.35f;
  float vad_min_silence = 0.25f;
  float vad_min_speech = 0.15f;
  float vad_max_speech = 15.0f;
  float vad_bypass_max_s = 35.0f;
  float vad_chunk_max_s = 26.0f;
  bool use_itn = true;
  bool use_vad = true;
  bool vad_short = false;  // bypass Silero VAD on <= vad_bypass_max_s when direct_engine_ is used (saves ~12ms/clip)
  bool supervised = false;
  bool prefer_fp32 = false;
  bool direct_xasr = true;
};

struct SegmentSpan {
  int64_t start_sample;
  int64_t end_sample;
};

class RecognizerPool {
 public:
  void Add(const SherpaOnnxOfflineRecognizer* rec) {
    all_.push_back(rec);
    free_.push_back(rec);
  }
  ~RecognizerPool() {
    for (const auto* r : all_) {
      if (r) SherpaOnnxDestroyOfflineRecognizer(r);
    }
  }
  const SherpaOnnxOfflineRecognizer* Acquire() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&]() { return !free_.empty(); });
    const SherpaOnnxOfflineRecognizer* r = free_.back();
    free_.pop_back();
    return r;
  }
  void Release(const SherpaOnnxOfflineRecognizer* r) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      free_.push_back(r);
    }
    cv_.notify_one();
  }
  size_t Size() const { return all_.size(); }

 private:
  std::vector<const SherpaOnnxOfflineRecognizer*> all_;
  std::vector<const SherpaOnnxOfflineRecognizer*> free_;
  std::mutex mu_;
  std::condition_variable cv_;
};

class Engine {
 public:
  explicit Engine(const ServerConfig& cfg) : cfg_(cfg) {
    fs::path dir(cfg.model_dir);
    std::string kind = cfg.model_kind;
    if (kind == "auto") {
      if (!cfg.llm.empty() || !FindModelFile(dir, "llm", !cfg.prefer_fp32).empty()) {
        kind = "funasr_nano";
      } else if (FindModelFile(dir, "joiner", !cfg.prefer_fp32).empty() &&
                 !FindModelFile(dir, "decoder", !cfg.prefer_fp32).empty()) {
        kind = "firered_aed";
      } else {
        kind = "transducer";
      }
    }

    auto make_recognizer = [&](int num_threads) -> const SherpaOnnxOfflineRecognizer* {
      SherpaOnnxOfflineRecognizerConfig rcfg;
      std::memset(&rcfg, 0, sizeof(rcfg));
      rcfg.feat_config.sample_rate = 16000;
      rcfg.feat_config.feature_dim = 80;
      rcfg.model_config.num_threads = num_threads;
      rcfg.model_config.provider = "cpu";
      rcfg.model_config.debug = 0;
      rcfg.decoding_method = cfg.decoding_method.c_str();
      rcfg.max_active_paths = cfg.max_active_paths;
      if (!cfg.hotwords_file.empty()) {
        rcfg.hotwords_file = cfg.hotwords_file.c_str();
        rcfg.hotwords_score = cfg.hotwords_score;
      }

      std::string tok_path = cfg.tokens.empty() ? (dir / "tokens.txt").string() : cfg.tokens;
      std::string enc, dec, joi, bpe_vocab_path, adaptor, llm, emb, qtok;
      if (kind == "funasr_nano") {
        adaptor = !cfg.encoder_adaptor.empty() ? cfg.encoder_adaptor : FindModelFile(dir, "encoder_adaptor", !cfg.prefer_fp32);
        llm = !cfg.llm.empty() ? cfg.llm : FindModelFile(dir, "llm", !cfg.prefer_fp32);
        emb = !cfg.embedding.empty() ? cfg.embedding : FindModelFile(dir, "embedding", !cfg.prefer_fp32);
        if (!cfg.tokenizer.empty()) qtok = cfg.tokenizer;
        else if (fs::exists(dir / "Qwen3-0.6B")) qtok = (dir / "Qwen3-0.6B").string();
        else qtok = (dir / "tokenizer").string();
        if (adaptor.empty() || llm.empty() || emb.empty() || !fs::exists(qtok)) {
          throw std::runtime_error("missing funasr_nano model files in " + cfg.model_dir);
        }
        rcfg.model_config.funasr_nano.encoder_adaptor = adaptor.c_str();
        rcfg.model_config.funasr_nano.llm = llm.c_str();
        rcfg.model_config.funasr_nano.embedding = emb.c_str();
        rcfg.model_config.funasr_nano.tokenizer = qtok.c_str();
        rcfg.model_config.funasr_nano.max_new_tokens = 512;
        rcfg.model_config.funasr_nano.temperature = 0.0f;
        rcfg.model_config.funasr_nano.top_p = 1.0f;
        rcfg.model_config.funasr_nano.seed = 42;
        rcfg.model_config.funasr_nano.itn = 1;
        rcfg.model_config.tokens = "";
      } else if (kind == "firered_aed") {
        enc = !cfg.encoder.empty() ? cfg.encoder : FindModelFile(dir, "encoder", !cfg.prefer_fp32);
        dec = !cfg.decoder.empty() ? cfg.decoder : FindModelFile(dir, "decoder", !cfg.prefer_fp32);
        if (enc.empty() || dec.empty() || !fs::exists(tok_path)) {
          throw std::runtime_error("missing firered_aed model files in " + cfg.model_dir);
        }
        rcfg.model_config.fire_red_asr.encoder = enc.c_str();
        rcfg.model_config.fire_red_asr.decoder = dec.c_str();
        rcfg.model_config.tokens = tok_path.c_str();
      } else {
        enc = !cfg.encoder.empty() ? cfg.encoder : FindModelFile(dir, "encoder", !cfg.prefer_fp32);
        dec = !cfg.decoder.empty() ? cfg.decoder : FindModelFile(dir, "decoder", !cfg.prefer_fp32);
        joi = !cfg.joiner.empty() ? cfg.joiner : FindModelFile(dir, "joiner", !cfg.prefer_fp32);
        if (enc.empty() || dec.empty() || joi.empty() || !fs::exists(tok_path)) {
          throw std::runtime_error("missing transducer model files in " + cfg.model_dir);
        }
        rcfg.model_config.transducer.encoder = enc.c_str();
        rcfg.model_config.transducer.decoder = dec.c_str();
        rcfg.model_config.transducer.joiner = joi.c_str();
        rcfg.model_config.tokens = tok_path.c_str();
        if (fs::exists(dir / "bpe.vocab")) {
          bpe_vocab_path = (dir / "bpe.vocab").string();
          rcfg.model_config.modeling_unit = "bpe";
          rcfg.model_config.bpe_vocab = bpe_vocab_path.c_str();
        } else {
          rcfg.model_config.modeling_unit = "cjkchar";
        }
      }
      const SherpaOnnxOfflineRecognizer* rec = SherpaOnnxCreateOfflineRecognizer(&rcfg);
      if (!rec) throw std::runtime_error("SherpaOnnxCreateOfflineRecognizer failed");
      return rec;
    };

    if (kind == "transducer" && cfg.direct_xasr && !cfg.prefer_fp32 &&
        cfg.decoding_method == "greedy_search" && cfg.hotwords_file.empty()) {
      std::string enc = !cfg.encoder.empty() ? cfg.encoder : FindModelFile(dir, "encoder", true);
      std::string dec = !cfg.decoder.empty() ? cfg.decoder : FindModelFile(dir, "decoder", false);
      std::string joi = !cfg.joiner.empty() ? cfg.joiner : FindModelFile(dir, "joiner", true);
      std::string tok = cfg.tokens.empty() ? (dir / "tokens.txt").string() : cfg.tokens;
      if (!enc.empty() && !dec.empty() && !joi.empty() && fs::exists(tok)) {
        try {
          direct_engine_ = std::make_unique<sglang_zipformer::DirectZipformerEngine>(enc, dec, joi, tok, cfg.threads);
        } catch (const std::exception& e) {
          std::cerr << "[direct_xasr fallback] " << e.what() << "\n";
          direct_engine_.reset();
        }
      }
    }

    if (!direct_engine_) {
      if (cfg.workers > 1 && cfg.chunk_threads > 0) {
        primary_pool_.Add(make_recognizer(cfg.threads));
        for (int i = 0; i < cfg.workers; ++i) {
          chunk_pool_.Add(make_recognizer(cfg.chunk_threads));
        }
        separate_pools_ = true;
      } else {
        int n_workers = std::max(1, cfg.workers);
        for (int i = 0; i < n_workers; ++i) {
          primary_pool_.Add(make_recognizer(cfg.threads));
        }
        separate_pools_ = false;
      }
    }

    if (cfg.use_vad) {
      std::string vad_path = cfg.vad_model;
      if (vad_path.empty()) {
        if (fs::exists(dir / "silero_vad_v5.onnx")) vad_path = (dir / "silero_vad_v5.onnx").string();
        else if (fs::exists(dir / "silero_vad.onnx")) vad_path = (dir / "silero_vad.onnx").string();
        else if (fs::exists(dir.parent_path() / "silero_vad_v5.onnx")) vad_path = (dir.parent_path() / "silero_vad_v5.onnx").string();
        else if (fs::exists(dir / "silero_vad.int8.onnx")) vad_path = (dir / "silero_vad.int8.onnx").string();
        else if (fs::exists(dir.parent_path() / "silero_vad.int8.onnx")) vad_path = (dir.parent_path() / "silero_vad.int8.onnx").string();
      }
      if (!vad_path.empty() && fs::exists(vad_path)) {
        SherpaOnnxVadModelConfig vcfg;
        std::memset(&vcfg, 0, sizeof(vcfg));
        vcfg.silero_vad.model = vad_path.c_str();
        vcfg.silero_vad.threshold = cfg.vad_threshold;
        vcfg.silero_vad.min_silence_duration = cfg.vad_min_silence;
        vcfg.silero_vad.min_speech_duration = cfg.vad_min_speech;
        vcfg.silero_vad.max_speech_duration = cfg.vad_max_speech;
        vcfg.silero_vad.window_size = 512;
        vcfg.sample_rate = 16000;
        vcfg.num_threads = 1;
        vcfg.provider = "cpu";
        vad_ = SherpaOnnxCreateVoiceActivityDetector(&vcfg, 180.0f);
        vad_path_loaded_ = vad_path;
      }
    }
  }

  ~Engine() {
    if (vad_) SherpaOnnxDestroyVoiceActivityDetector(vad_);
  }

  std::vector<SegmentSpan> DetectSpeech(const std::vector<float>& audio, float threshold_override = -1.0f) {
    (void)threshold_override;
    std::vector<SegmentSpan> segs;
    if (!vad_) {
      if (!audio.empty()) segs.push_back({0, static_cast<int64_t>(audio.size())});
      return segs;
    }
    std::lock_guard<std::mutex> lock(vad_mu_);
    SherpaOnnxVoiceActivityDetectorReset(vad_);
    const int32_t win = 512;
    size_t i = 0;
    while (i < audio.size()) {
      int32_t chunk = static_cast<int32_t>(std::min<size_t>(win, audio.size() - i));
      SherpaOnnxVoiceActivityDetectorAcceptWaveform(vad_, audio.data() + i, chunk);
      while (!SherpaOnnxVoiceActivityDetectorEmpty(vad_)) {
        const SherpaOnnxSpeechSegment* seg = SherpaOnnxVoiceActivityDetectorFront(vad_);
        if (seg && seg->n > 0) {
          segs.push_back({seg->start, seg->start + seg->n});
        }
        SherpaOnnxDestroySpeechSegment(seg);
        SherpaOnnxVoiceActivityDetectorPop(vad_);
      }
      i += static_cast<size_t>(chunk);
    }
    SherpaOnnxVoiceActivityDetectorFlush(vad_);
    while (!SherpaOnnxVoiceActivityDetectorEmpty(vad_)) {
      const SherpaOnnxSpeechSegment* seg = SherpaOnnxVoiceActivityDetectorFront(vad_);
      if (seg && seg->n > 0) {
        segs.push_back({seg->start, seg->start + seg->n});
      }
      SherpaOnnxDestroySpeechSegment(seg);
      SherpaOnnxVoiceActivityDetectorPop(vad_);
    }
    return segs;
  }

  std::string TranscribeOn(RecognizerPool& pool, const float* samples, size_t n) {
    if (n == 0) return "";
    const SherpaOnnxOfflineRecognizer* rec = pool.Acquire();
    std::string text;
    try {
      const SherpaOnnxOfflineStream* st = SherpaOnnxCreateOfflineStream(rec);
      SherpaOnnxAcceptWaveformOffline(st, 16000, samples, static_cast<int32_t>(n));
      SherpaOnnxDecodeOfflineStream(rec, st);
      const SherpaOnnxOfflineRecognizerResult* res = SherpaOnnxGetOfflineStreamResult(st);
      if (res && res->text) text = res->text;
      if (res) SherpaOnnxDestroyOfflineRecognizerResult(res);
      SherpaOnnxDestroyOfflineStream(st);
    } catch (...) {
      pool.Release(rec);
      throw;
    }
    pool.Release(rec);
    return text;
  }

  std::string TranscribeRaw(const float* samples, size_t n) {
    if (direct_engine_) {
      if (n == 0) return "";
      return direct_engine_->Transcribe(samples, n);
    }
    return TranscribeOn(primary_pool_, samples, n);
  }

  std::string TranscribeSelective(const std::vector<float>& audio, bool apply_itn) {
    if (audio.empty()) return "";
    const double dur_s = static_cast<double>(audio.size()) / 16000.0;
    std::string raw_text;

    if (!vad_) {
      raw_text = TranscribeRaw(audio.data(), audio.size());
    } else if (direct_engine_ && !cfg_.vad_short && dur_s <= cfg_.vad_bypass_max_s) {
      // Fast silence guard (< -58 dBFS RMS) avoids running Silero VAD on every short dictation
      double energy = 0.0;
      for (float v : audio) energy += static_cast<double>(v) * v;
      if (energy / static_cast<double>(audio.size()) < 1e-6) return "";
      raw_text = TranscribeRaw(audio.data(), audio.size());
    } else {
      auto segs = DetectSpeech(audio);
      if (segs.empty()) return "";

      if (dur_s <= cfg_.vad_bypass_max_s) {
        raw_text = TranscribeRaw(audio.data(), audio.size());
      } else {
        const int64_t max_chunk = static_cast<int64_t>(cfg_.vad_chunk_max_s * 16000.0);
        const int64_t merge_gap = static_cast<int64_t>(0.6 * 16000.0);
        const int64_t pad = static_cast<int64_t>(0.20 * 16000.0);
        const int64_t n_total = static_cast<int64_t>(audio.size());

        std::vector<SegmentSpan> merged;
        for (const auto& sg : segs) {
          if (merged.empty()) {
            merged.push_back(sg);
          } else {
            auto& back = merged.back();
            if (sg.start_sample - back.end_sample <= merge_gap &&
                (sg.end_sample - back.start_sample) <= max_chunk) {
              back.end_sample = sg.end_sample;
            } else {
              merged.push_back(sg);
            }
          }
        }

        std::vector<SegmentSpan> final_spans;
        const int64_t win_len = 800;  // 50ms at 16kHz
        const int64_t step = 400;     // 25ms step
        for (const auto& sp : merged) {
          int64_t cur = sp.start_sample;
          while (sp.end_sample - cur > max_chunk) {
            int64_t lo = cur + (max_chunk * 6) / 10;
            int64_t hi = std::min(sp.end_sample, cur + max_chunk);
            int64_t best_pos = hi;
            double best_rms = std::numeric_limits<double>::infinity();
            int64_t limit = std::max(lo + 1, hi - win_len);
            for (int64_t pos = lo; pos < limit; pos += step) {
              double e = 0.0;
              int64_t endp = std::min(n_total, pos + win_len);
              for (int64_t k = pos; k < endp; ++k) {
                double v = audio[static_cast<size_t>(k)];
                e += v * v;
              }
              double rms = e / std::max<int64_t>(1, endp - pos);
              if (rms < best_rms) {
                best_rms = rms;
                best_pos = pos + win_len / 2;
              }
            }
            final_spans.push_back({std::max<int64_t>(0, cur - pad), std::min(n_total, best_pos + pad)});
            cur = best_pos;
          }
          final_spans.push_back({std::max<int64_t>(0, cur - pad), std::min(n_total, sp.end_sample + pad)});
        }

        RecognizerPool& pool = separate_pools_ ? chunk_pool_ : primary_pool_;
        size_t n_spans = final_spans.size();
        std::vector<std::string> raw_pieces(n_spans);
        if (!direct_engine_ && n_spans > 1 && pool.Size() > 1) {
          size_t n_threads = std::min(pool.Size(), n_spans);
          std::atomic<size_t> next_idx{0};
          auto worker_fn = [&]() {
            while (true) {
              size_t idx = next_idx.fetch_add(1);
              if (idx >= n_spans) break;
              const auto& sp = final_spans[idx];
              if (sp.end_sample > sp.start_sample) {
                raw_pieces[idx] = TranscribeOn(
                    pool,
                    audio.data() + sp.start_sample,
                    static_cast<size_t>(sp.end_sample - sp.start_sample));
              }
            }
          };
          std::vector<std::thread> threads;
          threads.reserve(n_threads - 1);
          for (size_t t = 1; t < n_threads; ++t) {
            threads.emplace_back(worker_fn);
          }
          worker_fn();
          for (auto& th : threads) th.join();
        } else {
          for (size_t idx = 0; idx < n_spans; ++idx) {
            const auto& sp = final_spans[idx];
            if (sp.end_sample > sp.start_sample) {
              raw_pieces[idx] = TranscribeRaw(
                  audio.data() + sp.start_sample,
                  static_cast<size_t>(sp.end_sample - sp.start_sample));
            }
          }
        }
        std::vector<std::string> pieces;
        pieces.reserve(n_spans);
        for (auto& p : raw_pieces) {
          if (!p.empty()) pieces.push_back(std::move(p));
        }
        raw_text = cpu_asr::SmartJoinChunks(pieces);
      }
    }

    if (apply_itn) {
      return cpu_asr::SmartPostprocess(raw_text);
    }
    return raw_text;
  }

  std::map<std::string, int> RequestStates() const {
    return {{"running", active_.load()}};
  }
  std::atomic<int>& active_counter() { return active_; }
  const std::string& vad_path() const { return vad_path_loaded_; }

 private:
  ServerConfig cfg_;
  std::unique_ptr<sglang_zipformer::DirectZipformerEngine> direct_engine_;
  RecognizerPool primary_pool_;
  RecognizerPool chunk_pool_;
  bool separate_pools_ = false;
  const SherpaOnnxVoiceActivityDetector* vad_ = nullptr;
  std::string vad_path_loaded_;
  std::mutex vad_mu_;
  std::atomic<int> active_{0};
};

// Lightweight HTTP request parser & multipart reader
struct HttpRequest {
  std::string method;
  std::string path;
  std::map<std::string, std::string> headers;
  std::string body;
};

bool SendAll(sock_t s, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
#ifdef _WIN32
    int n = send(s, data + off, static_cast<int>(len - off), 0);
#else
    ssize_t n = send(s, data + off, len - off, 0);
#endif
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool ReadHttpRequest(sock_t s, HttpRequest& req) {
  std::string raw;
  raw.reserve(4096);
  char buf[8192];
  size_t header_end = std::string::npos;
  while ((header_end = raw.find("\r\n\r\n")) == std::string::npos) {
#ifdef _WIN32
    int n = recv(s, buf, sizeof(buf), 0);
#else
    ssize_t n = recv(s, buf, sizeof(buf), 0);
#endif
    if (n <= 0) return false;
    raw.append(buf, static_cast<size_t>(n));
    if (raw.size() > 1048576) return false;
  }
  std::string hdr = raw.substr(0, header_end);
  std::string rest = raw.substr(header_end + 4);

  std::istringstream iss(hdr);
  std::string line;
  if (!std::getline(iss, line)) return false;
  if (!line.empty() && line.back() == '\r') line.pop_back();
  {
    std::istringstream rl(line);
    std::string ver;
    rl >> req.method >> req.path >> ver;
    size_t q = req.path.find('?');
    if (q != std::string::npos) req.path.resize(q);
  }
  while (std::getline(iss, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    size_t col = line.find(':');
    if (col != std::string::npos) {
      std::string k = LowerAscii(line.substr(0, col));
      std::string v = line.substr(col + 1);
      size_t l = 0;
      while (l < v.size() && (v[l] == ' ' || v[l] == '\t')) ++l;
      req.headers[k] = v.substr(l);
    }
  }

  auto te_it = req.headers.find("transfer-encoding");
  bool chunked = (te_it != req.headers.end() && Contains(LowerAscii(te_it->second), "chunked"));
  if (chunked) {
    // Decode HTTP/1.1 chunked encoding
    size_t pos = 0;
    auto ensure_bytes = [&](size_t needed) -> bool {
      while (rest.size() - pos < needed) {
#ifdef _WIN32
        int n = recv(s, buf, sizeof(buf), 0);
#else
        ssize_t n = recv(s, buf, sizeof(buf), 0);
#endif
        if (n <= 0) return false;
        rest.append(buf, static_cast<size_t>(n));
      }
      return true;
    };
    while (true) {
      size_t crlf = std::string::npos;
      while ((crlf = rest.find("\r\n", pos)) == std::string::npos) {
        if (!ensure_bytes(rest.size() - pos + 1)) return false;
      }
      std::string sz_hex = rest.substr(pos, crlf - pos);
      size_t semi = sz_hex.find(';');
      if (semi != std::string::npos) sz_hex.resize(semi);
      size_t chunk_sz = std::strtoull(sz_hex.c_str(), nullptr, 16);
      pos = crlf + 2;
      if (chunk_sz == 0) break;
      if (!ensure_bytes(chunk_sz + 2)) return false;
      req.body.append(rest, pos, chunk_sz);
      pos += chunk_sz + 2;
    }
  } else {
    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) content_len = std::strtoull(cl_it->second.c_str(), nullptr, 10);
    req.body = std::move(rest);
    while (req.body.size() < content_len) {
#ifdef _WIN32
      int n = recv(s, buf, sizeof(buf), 0);
#else
      ssize_t n = recv(s, buf, sizeof(buf), 0);
#endif
      if (n <= 0) break;
      req.body.append(buf, static_cast<size_t>(n));
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
  }
  return true;
}

struct FormPart {
  std::string filename;
  std::string data;
};

std::map<std::string, FormPart> ParseMultipart(const std::string& content_type, const std::string& body) {
  std::map<std::string, FormPart> parts;
  size_t bpos = LowerAscii(content_type).find("boundary=");
  if (bpos == std::string::npos) return parts;
  std::string boundary = content_type.substr(bpos + 9);
  size_t semi = boundary.find(';');
  if (semi != std::string::npos) boundary.resize(semi);
  while (!boundary.empty() && (boundary.front() == '"' || boundary.front() == ' ')) boundary.erase(boundary.begin());
  while (!boundary.empty() && (boundary.back() == '"' || boundary.back() == ' ')) boundary.pop_back();
  std::string delim = "--" + boundary;
  size_t pos = body.find(delim);
  while (pos != std::string::npos) {
    pos += delim.size();
    if (pos + 2 <= body.size() && body.compare(pos, 2, "--") == 0) break;
    if (pos + 2 <= body.size() && body.compare(pos, 2, "\r\n") == 0) pos += 2;
    size_t hend = body.find("\r\n\r\n", pos);
    if (hend == std::string::npos) break;
    std::string phead = body.substr(pos, hend - pos);
    size_t dstart = hend + 4;
    size_t next = body.find("\r\n" + delim, dstart);
    if (next == std::string::npos) break;
    std::string pdata = body.substr(dstart, next - dstart);

    std::string name, fname;
    size_t npos = phead.find("name=\"");
    if (npos != std::string::npos) {
      npos += 6;
      size_t nend = phead.find('"', npos);
      if (nend != std::string::npos) name = phead.substr(npos, nend - npos);
    }
    size_t fpos = phead.find("filename=\"");
    if (fpos != std::string::npos) {
      fpos += 10;
      size_t fend = phead.find('"', fpos);
      if (fend != std::string::npos) fname = phead.substr(fpos, fend - fpos);
    }
    if (!name.empty()) {
      parts[name] = {std::move(fname), std::move(pdata)};
    }
    pos = next + 2;
  }
  return parts;
}

void SendHttpJson(sock_t s, int code, const std::string& reason, const std::string& json_body) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << code << " " << reason << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << json_body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << json_body;
  std::string msg = oss.str();
  SendAll(s, msg.data(), msg.size());
}

void HandleClient(sock_t client, Engine* engine, const ServerConfig* cfg) {
  HttpRequest req;
  if (!ReadHttpRequest(client, req)) {
    CloseSock(client);
    return;
  }

  if (req.method == "GET" && req.path == "/health") {
    std::ostringstream js;
    js << "{\"status\":\"healthy\",\"running\":true,\"request_states\":{\"running\":"
       << engine->active_counter().load() << "}}";
    SendHttpJson(client, 200, "OK", js.str());
    CloseSock(client);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/models") {
    std::string js = "{\"object\":\"list\",\"data\":[{\"id\":\"" + JsonEscape(cfg->model_name) + "\",\"object\":\"model\"}]}";
    SendHttpJson(client, 200, "OK", js);
    CloseSock(client);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/vad/speech_timestamps") {
    auto ct_it = req.headers.find("content-type");
    auto parts = ParseMultipart(ct_it != req.headers.end() ? ct_it->second : "", req.body);
    auto fit = parts.find("file");
    if (fit == parts.end()) {
      SendHttpJson(client, 400, "Bad Request", "{\"detail\":\"file is required\"}");
      CloseSock(client);
      return;
    }
    try {
      auto wav = DecodeWav(fit->second.data);
      auto segs = engine->DetectSpeech(wav.samples_16k);
      std::ostringstream js;
      js << "{\"sample_rate\":16000,\"timestamps\":[";
      for (size_t i = 0; i < segs.size(); ++i) {
        if (i > 0) js << ",";
        double st = static_cast<double>(segs[i].start_sample) / 16000.0;
        double en = static_cast<double>(segs[i].end_sample) / 16000.0;
        js << "{\"start\":" << st << ",\"end\":" << en << "}";
      }
      js << "]}";
      SendHttpJson(client, 200, "OK", js.str());
    } catch (const std::exception& e) {
      SendHttpJson(client, 400, "Bad Request", "{\"detail\":\"" + JsonEscape(e.what()) + "\"}");
    }
    CloseSock(client);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/audio/transcriptions") {
    auto ct_it = req.headers.find("content-type");
    auto parts = ParseMultipart(ct_it != req.headers.end() ? ct_it->second : "", req.body);
    auto fit = parts.find("file");
    if (fit == parts.end()) {
      SendHttpJson(client, 400, "Bad Request", "{\"detail\":\"file is required\"}");
      CloseSock(client);
      return;
    }
    bool stream = false;
    if (auto it = parts.find("stream"); it != parts.end()) {
      std::string v = LowerAscii(it->second.data);
      stream = (v == "1" || v == "true" || v == "yes" || v == "on");
    }
    bool apply_itn = cfg->use_itn;
    if (auto it = parts.find("itn"); it != parts.end()) {
      std::string v = LowerAscii(it->second.data);
      if (v == "0" || v == "false" || v == "off" || v == "no") apply_itn = false;
      else if (v == "1" || v == "true" || v == "on" || v == "yes") apply_itn = true;
    }

    WavDecodeResult wav;
    try {
      wav = DecodeWav(fit->second.data);
    } catch (const std::exception& e) {
      SendHttpJson(client, 400, "Bad Request", "{\"detail\":\"" + JsonEscape(e.what()) + "\"}");
      CloseSock(client);
      return;
    }

    engine->active_counter().fetch_add(1);
    if (!stream) {
      try {
        std::string txt = engine->TranscribeSelective(wav.samples_16k, apply_itn);
        SendHttpJson(client, 200, "OK", "{\"text\":\"" + JsonEscape(txt) + "\"}");
      } catch (const std::exception& e) {
        SendHttpJson(client, 500, "Internal Server Error", "{\"detail\":\"" + JsonEscape(e.what()) + "\"}");
      }
      engine->active_counter().fetch_sub(1);
      CloseSock(client);
      return;
    }

    // Streaming SSE mode with 250ms heartbeat matching sglang_omni_mlx/native
    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n";
    if (!SendAll(client, hdr.data(), hdr.size())) {
      engine->active_counter().fetch_sub(1);
      CloseSock(client);
      return;
    }
    auto fut = std::async(std::launch::async, [&]() {
      return engine->TranscribeSelective(wav.samples_16k, apply_itn);
    });
    while (fut.wait_for(std::chrono::milliseconds(250)) != std::future_status::ready) {
      if (!SendAll(client, ":\n\n", 3)) break;
    }
    try {
      std::string txt = fut.get();
      std::string ev = "data: {\"type\":\"transcript.text.done\",\"text\":\"" + JsonEscape(txt) + "\"}\n\n";
      SendAll(client, ev.data(), ev.size());
    } catch (...) {
      const char* err_ev = "data: {\"type\":\"error\",\"error\":{\"type\":\"server_error\",\"code\":\"transcription_failed\"}}\n\n";
      SendAll(client, err_ev, std::strlen(err_ev));
    }
    const char* done_ev = "data: [DONE]\n\n";
    SendAll(client, done_ev, std::strlen(done_ev));
    engine->active_counter().fetch_sub(1);
    CloseSock(client);
    return;
  }

  SendHttpJson(client, 404, "Not Found", "{\"detail\":\"not found\"}");
  CloseSock(client);
}

ServerConfig ParseArgs(int argc, char** argv) {
  ServerConfig cfg;
  for (int i = 1; i < argc; ++i) {
    std::string f = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(f + " requires a value");
      return argv[++i];
    };
    if (f == "--supervised") cfg.supervised = true;
    else if (f == "--no-vad") cfg.use_vad = false;
    else if (f == "--vad-short") cfg.vad_short = true;
    else if (f == "--no-itn") cfg.use_itn = false;
    else if (f == "--no-direct") cfg.direct_xasr = false;
    else if (f == "--direct") cfg.direct_xasr = true;
    else if (f == "--fp32") cfg.prefer_fp32 = true;
    else if (f == "--host") cfg.host = need();
    else if (f == "--port") cfg.port = std::stoi(need());
    else if (f == "--model-directory" || f == "--model-path") cfg.model_dir = need();
    else if (f == "--model-kind") cfg.model_kind = need();
    else if (f == "--model-name") cfg.model_name = need();
    else if (f == "--vad-model") cfg.vad_model = need();
    else if (f == "--threads") cfg.threads = std::max(1, std::stoi(need()));
    else if (f == "--workers") cfg.workers = std::max(1, std::stoi(need()));
    else if (f == "--chunk-threads") cfg.chunk_threads = std::max(0, std::stoi(need()));
    else if (f == "--decoding-method") cfg.decoding_method = need();
    else if (f == "--max-active-paths") cfg.max_active_paths = std::max(1, std::stoi(need()));
    else if (f == "--hotwords-file") cfg.hotwords_file = need();
    else if (f == "--hotwords-score") cfg.hotwords_score = std::stof(need());
    else if (f == "--encoder") cfg.encoder = need();
    else if (f == "--decoder") cfg.decoder = need();
    else if (f == "--joiner") cfg.joiner = need();
    else if (f == "--tokens") cfg.tokens = need();
    else if (f == "--vad-bypass-max-s") cfg.vad_bypass_max_s = std::stof(need());
    else if (f == "--vad-chunk-max-s") cfg.vad_chunk_max_s = std::stof(need());
    else if (f == "--itn") {
      std::string v = LowerAscii(need());
      cfg.use_itn = !(v == "off" || v == "0" || v == "false");
    }
    else if (f == "--startup-timeout-s" || f == "--cache-limit-mb") {
      (void)need();  // Voxt compatibility
    } else if (f == "--help" || f == "-h") {
      std::cout << "Usage: cpu_asr_server --model-directory DIR [--host 127.0.0.1] [--port 0] [--threads 4] [--vad-model PATH] [--supervised]\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown argument " + f);
    }
  }
  if (cfg.model_dir.empty()) throw std::invalid_argument("--model-directory is required");
  if (cfg.model_name.empty()) cfg.model_name = "voxt-cpu-asr";
  return cfg;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  WSADATA wsa;
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
    std::cerr << "WSAStartup failed\n";
    return 1;
  }
#else
  std::signal(SIGPIPE, SIG_IGN);
#endif

  ServerConfig cfg;
  try {
    cfg = ParseArgs(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << argv[0] << ": " << e.what() << "\n";
    return 2;
  }

  std::atomic<bool> stop_flag{false};
  std::thread stdin_thread;
  if (cfg.supervised) {
    stdin_thread = std::thread([&]() {
      std::string line;
      while (std::getline(std::cin, line)) {
        if (Contains(line, "\"shutdown\"")) {
          stop_flag.store(true);
          return;
        }
      }
      stop_flag.store(true);
    });
  }

  auto t0 = std::chrono::steady_clock::now();
  std::unique_ptr<Engine> engine;
  try {
    engine = std::make_unique<Engine>(cfg);
  } catch (const std::exception& e) {
    if (cfg.supervised) {
      std::cout << "{\"event\":\"failed\",\"reason\":\"" << JsonEscape(e.what()) << "\"}" << std::endl;
    } else {
      std::cerr << "load failed: " << e.what() << "\n";
    }
    return 1;
  }
  double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
  if (srv == kInvalidSock) {
    std::cerr << "socket() failed\n";
    return 1;
  }
  int yes = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
  inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr);
  if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(srv, 64) != 0) {
    std::cerr << "bind/listen failed\n";
    CloseSock(srv);
    return 1;
  }

  sockaddr_in bound{};
  socklen_t blen = sizeof(bound);
  getsockname(srv, reinterpret_cast<sockaddr*>(&bound), &blen);
  int actual_port = ntohs(bound.sin_port);

  std::cout << "{\"event\":\"ready\",\"host\":\"" << JsonEscape(cfg.host)
            << "\",\"port\":" << actual_port
            << ",\"model_name\":\"" << JsonEscape(cfg.model_name)
            << "\",\"server_pid\":" << GetPid()
            << ",\"startup_s\":" << load_s
            << ",\"vad\":\"" << JsonEscape(engine->vad_path()) << "\"}"
            << std::endl;

  while (!stop_flag.load()) {
#ifdef _WIN32
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(srv, &rfds);
    TIMEVAL tv{0, 100000};
    int rc = select(0, &rfds, nullptr, nullptr, &tv);
#else
    pollfd pfd{srv, POLLIN, 0};
    int rc = poll(&pfd, 1, 100);
#endif
    if (rc <= 0) continue;
    sock_t cli = accept(srv, nullptr, nullptr);
    if (cli == kInvalidSock) continue;
    std::thread(HandleClient, cli, engine.get(), &cfg).detach();
  }

  CloseSock(srv);
  if (stdin_thread.joinable()) stdin_thread.join();
  if (cfg.supervised) {
    std::cout << "{\"event\":\"stopped\"}" << std::endl;
  }
#ifdef _WIN32
  WSACleanup();
#endif
  return 0;
}
