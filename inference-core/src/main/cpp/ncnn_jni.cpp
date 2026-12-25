// Yakuyomi 引擎的 NCNN 推論橋（去字 + 偵測 + 人物分割 + OCR）。handle-based：模型 createNet 載一次、
// pipeline 每頁復用同一 ncnn::Net（不像 sandbox benchmark 每次重載）。
#include <jni.h>
#include <android/log.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "allocator.h"
#include "net.h"
#include "cpu.h"
#include "layer.h"
#include "layer_type.h"

#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "yakuyomi_ncnn", __VA_ARGS__)

// Net's default local pools retain the high-water marks of every page/strip until model teardown.
// Reuse allocations within one forward, then release them. Each concurrent OCR call owns its pools.
// Declare this BEFORE every Mat/Extractor so their references die before the allocators.
struct ForwardPools {
    ncnn::PoolAllocator blobs;
    ncnn::PoolAllocator workspace;
    ForwardPools() {
        blobs.set_size_compare_ratio(0.f);
        workspace.set_size_compare_ratio(0.f);
    }
    void configure(ncnn::Extractor& extractor) {
        extractor.set_blob_allocator(&blobs);
        extractor.set_workspace_allocator(&workspace);
    }
};

static int clampThreadCount(jint requested) {
    const int maxCpus = std::max(1, ncnn::get_cpu_count());
    if (requested < 1) return 1;
    return (requested < maxCpus) ? static_cast<int>(requested) : maxCpus;
}

namespace {
struct ScopedFd {
    int fd;
    explicit ScopedFd(int f) : fd(f) {}
    ~ScopedFd() {
        if (fd >= 0) ::close(fd);
    }
    int release() {
        const int f = fd;
        fd = -1;
        return f;
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

struct ScopedFile {
    FILE* fp;
    explicit ScopedFile(FILE* f) : fp(f) {}
    ~ScopedFile() {
        if (fp != nullptr) ::fclose(fp);
    }
    ScopedFile(const ScopedFile&) = delete;
    ScopedFile& operator=(const ScopedFile&) = delete;
};
} // namespace

static bool isProcSelfFdPath(const char* path) {
    if (path == nullptr) return false;
    static constexpr const char kPrefix[] = "/proc/self/fd/";
    static constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
    for (size_t i = 0; i < kPrefixLen; ++i) {
        if (path[i] != kPrefix[i]) return false;
    }
    const char* digits = path + kPrefixLen;
    size_t count = 0;
    while (digits[count] != '\0') {
        if (digits[count] < '0' || digits[count] > '9') return false;
        ++count;
        if (count > 10) return false;
    }
    return count >= 1;
}

static bool readAndValidateNcnnTextParamFile(const char* path, std::unique_ptr<char[]>& outText) {
    if (path == nullptr || path[0] == '\0') return false;
    const int openFlags = isProcSelfFdPath(path) ? (O_RDONLY | O_CLOEXEC) : (O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    ScopedFd fd(::open(path, openFlags));
    if (fd.fd < 0) return false;

    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode)) return false;

    constexpr uint64_t kMaxParamBytes = 16ULL * 1024ULL * 1024ULL;
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > kMaxParamBytes) return false;

    const size_t expectedSize = static_cast<size_t>(st.st_size);
    std::unique_ptr<char[]> buf(new (std::nothrow) char[expectedSize + 1]());
    if (!buf) return false;
    size_t totalRead = 0;
    while (totalRead < expectedSize) {
        const ssize_t n = ::read(fd.fd, buf.get() + totalRead, expectedSize - totalRead);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        totalRead += static_cast<size_t>(n);
    }
    char extra = 0;
    while (true) {
        const ssize_t n = ::read(fd.fd, &extra, 1);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n > 0) return false;
        break;
    }

    if (std::memchr(buf.get(), '\0', expectedSize) != nullptr) return false;

    constexpr size_t kMaxLineBytes = 65536;
    size_t lineLen = 0;
    for (size_t i = 0; i < expectedSize; ++i) {
        if (buf[i] == '\n') {
            lineLen = 0;
        } else {
            lineLen++;
            if (lineLen > kMaxLineBytes) return false;
        }
    }

    auto isAsciiSpace = [](char c) -> bool {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    auto parsePositiveInt = [&](size_t& pos, uint64_t maxAllowed, uint64_t& out) -> bool {
        if (pos >= expectedSize) return false;
        const size_t start = pos;
        uint64_t val = 0;
        while (pos < expectedSize && buf[pos] >= '0' && buf[pos] <= '9') {
            const uint64_t digit = static_cast<uint64_t>(buf[pos] - '0');
            if (val > (maxAllowed - digit) / 10) return false;
            val = val * 10 + digit;
            pos++;
        }
        if (pos == start) return false;
        out = val;
        return true;
    };

    size_t pos = 0;
    while (pos < expectedSize && isAsciiSpace(buf[pos])) pos++;

    uint64_t magic = 0;
    if (!parsePositiveInt(pos, 7767517ULL, magic) || magic != 7767517ULL) return false;
    if (pos >= expectedSize || !isAsciiSpace(buf[pos])) return false;

    while (pos < expectedSize && isAsciiSpace(buf[pos])) pos++;
    uint64_t layerCount = 0;
    if (!parsePositiveInt(pos, 16384ULL, layerCount) || layerCount < 1 || layerCount > 16384ULL) return false;
    if (pos >= expectedSize || !isAsciiSpace(buf[pos])) return false;

    while (pos < expectedSize && isAsciiSpace(buf[pos])) pos++;
    uint64_t blobCount = 0;
    if (!parsePositiveInt(pos, 65536ULL, blobCount) || blobCount < 1 || blobCount > 65536ULL) return false;
    if (pos < expectedSize && !isAsciiSpace(buf[pos])) return false;

    outText = std::move(buf);
    return true;
}

static int loadValidatedNcnnTextParam(ncnn::Net* net, const char* path) {
    std::unique_ptr<char[]> paramText;
    if (!readAndValidateNcnnTextParamFile(path, paramText)) return -1;
    return net->load_param_mem(paramText.get());
}

static int loadValidatedNcnnModelBin(ncnn::Net* net, const char* path) {
    if (path == nullptr || path[0] == '\0') return -1;
    const int openFlags = isProcSelfFdPath(path) ? (O_RDONLY | O_CLOEXEC) : (O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    ScopedFd fd(::open(path, openFlags));
    if (fd.fd < 0) return -1;

    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode)) return -1;

    constexpr uint64_t kMaxModelBytes = 512ULL * 1024ULL * 1024ULL;
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > kMaxModelBytes) return -1;

    FILE* fp = ::fdopen(fd.fd, "rb");
    if (fp == nullptr) return -1;
    fd.release();
    ScopedFile scopedFp(fp);
    return net->load_model(scopedFp.fp);
}

// 載 .param/.bin 進 net；load_param 失敗即立刻清理返回，絕不呼叫 load_model。失敗 delete 並回 0。
static jlong loadNet(JNIEnv* env, ncnn::Net* net, jstring paramPath, jstring binPath) {
    if (!paramPath || !binPath) {
        delete net;
        return 0;
    }
    const char* pp = env->GetStringUTFChars(paramPath, nullptr);
    if (!pp) {
        delete net;
        return 0;
    }
    const int r1 = loadValidatedNcnnTextParam(net, pp);
    env->ReleaseStringUTFChars(paramPath, pp);
    if (r1 != 0) {
        LOGW("ncnn load fail param=%d (model skipped)", r1);
        delete net;
        return 0;
    }
    const char* bp = env->GetStringUTFChars(binPath, nullptr);
    if (!bp) {
        delete net;
        return 0;
    }
    const int r2 = loadValidatedNcnnModelBin(net, bp);
    env->ReleaseStringUTFChars(binPath, bp);
    if (r2 != 0) {
        LOGW("ncnn load fail param=%d model=%d", r1, r2);
        delete net;
        return 0;
    }
    return (jlong) net;
}

// 載入 pnnx 轉出的 .param/.bin，回 native handle（ncnn::Net*，純 CPU、ncnn 預設選項）；0=失敗。
// （GPU/Vulkan 已移除：NCNN Vulkan 實測算不對 AOT-GAN，見 memory ncnn-vulkan-fp16。）
extern "C" JNIEXPORT jlong JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_createNetNative(
        JNIEnv* env, jobject, jstring paramPath, jstring binPath) {
    ncnn::Net* net = new (std::nothrow) ncnn::Net();
    if (!net) return 0;
    net->opt.use_local_pool_allocator = false;
    return loadNet(env, net, paramPath, binPath);
}

// createNet 加選項：numThreads（>0 才設；OCR 逐條並發時設 1——SimpleOMP 對 num_threads==1 的 parallel region 走 inline、
// 不碰共用 task queue，多條 strip 才能同時 forward 而不必進 Kotlin 端的 ncnnLock）；fp16Storage／fp16Arith 分開關：
// storage 關＝權重載入時轉 fp32、中間值 fp32；arith 關＝不用 fp16 指令算（ncnn 的 fp16s 路徑：存半精度、算單精度）。
extern "C" JNIEXPORT jlong JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_createNetExNative(
        JNIEnv* env, jobject, jstring paramPath, jstring binPath, jint numThreads, jboolean fp16Storage, jboolean fp16Arith) {
    ncnn::Net* net = new (std::nothrow) ncnn::Net();
    if (!net) return 0;
    net->opt.use_local_pool_allocator = false;
    if (numThreads > 0) net->opt.num_threads = clampThreadCount(numThreads);
    if (!fp16Storage) {
        net->opt.use_fp16_packed = false;
        net->opt.use_fp16_storage = false;
        net->opt.use_bf16_storage = false;
    }
    if (!fp16Arith) net->opt.use_fp16_arithmetic = false;
    return loadNet(env, net, paramPath, binPath);
}

// 建 SimpleOMP 常駐 worker 池：對一個 2 緒 ReLU 做一次 forward_inplace（arm 的 ReLU 迴圈帶 `omp parallel for
// num_threads(opt.num_threads)` → 一定進 __kmpc_fork_call → pthread_once 建池）。worker 繼承呼叫端執行緒的 nice／cgroup／名字，
// 所以 Kotlin 端只在一條剛設成 nice 0 的專用執行緒上呼叫（見 NcnnBackend.threadPoolReady）。回 0=OK。
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_initThreadPoolNative(JNIEnv*, jobject) {
    ncnn::Layer* relu = ncnn::create_layer_cpu(ncnn::LayerType::ReLU);
    if (!relu) return -1;
    ncnn::Option opt;
    opt.num_threads = clampThreadCount(2);
    ncnn::ParamDict pd;
    relu->load_param(pd);
    int rc = relu->create_pipeline(opt);
    if (rc == 0) {
        ncnn::Mat m(8, 8, 4);   // fp32、4 channel：走一般 fp32 路徑的 channel 迴圈
        if (m.empty()) {
            rc = -100;
        } else {
            m.fill(-1.f);
            rc = relu->forward_inplace(m, opt);
        }
        relu->destroy_pipeline(opt);
    }
    delete relu;
    return rc;
}

extern "C" JNIEXPORT void JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_releaseNet(JNIEnv*, jobject, jlong handle) {
    if (handle) delete (ncnn::Net*) handle;
}

// 這顆 CPU 有沒有 fp16 storage/arithmetic（arm82 asimdhp）。ncnn 的 fp16 路徑（convert_layout、各 arm 層的
// support_fp16_storage）全看這個；OCR 的混合精度 param 裡的 Cast 層宣告「進來的是 fp16」，沒 asimdhp 的機器 blob 是 fp32、
// Cast 會靜默吐垃圾 → Kotlin 端據此退回原 param。
extern "C" JNIEXPORT jboolean JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_cpuSupportsFp16Native(JNIEnv*, jobject) {
#if __aarch64__
    return ncnn::cpu_support_arm_asimdhp() ? JNI_TRUE : JNI_FALSE;
#else
    return JNI_FALSE;
#endif
}

// DBNet 偵測（m-i-t default 偵測器）：in0[3,s,s] → out0=db[2,s,s]（raw logits，全解析度）+ out1=mask[1,s/2,s/2]（已 sigmoid，半解析度）。
static constexpr bool sameMaskAspect(uint64_t w, uint64_t h, uint64_t inW, uint64_t inH) {
    return w * inH == h * inW;
}
static_assert(!sameMaskAspect(256, 512, 512, 512), "unequal strides");
static_assert(sameMaskAspect(512, 512, 512, 512) && sameMaskAspect(256, 256, 512, 512), "square");
static_assert(sameMaskAspect(512, 768, 512, 768) && sameMaskAspect(256, 384, 512, 768), "rectangular");

static bool checkedFloatSpan(uint64_t count, size_t* outSize) {
    constexpr uint64_t maxJsize = static_cast<uint64_t>(std::numeric_limits<jsize>::max());
    constexpr uint64_t maxFloats = static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(float));
    if (count == 0 || count > maxJsize || count > maxFloats) return false;
    *outSize = static_cast<size_t>(count);
    return true;
}

// ★ out1 半/全解析度平台不定（x86 半、arm64 全）→ 動態讀 mat 的 .w/.h/.c 決定複製量，絕不寫死 s*s（否則越界）。
// 填 dbOut[2*s*s]（逐 channel db.w*db.h）+ maskOut[(s/2)*(s/2)]。回傳 mask.h（>0=OK，Kotlin 據此驗半解析度假設）。
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_detectDbnetNative(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray chw, jint inW, jint inH, jfloatArray dbOut, jfloatArray maskOut) {
    if (!handle) return -1;
    ncnn::Net* net = (ncnn::Net*) handle;
    if (!chw || !dbOut || !maskOut) return -2;
    if (inW <= 0 || inH <= 0) return -2;
    const uint64_t area64 = static_cast<uint64_t>(inW) * static_cast<uint64_t>(inH);
    size_t chwNeed = 0;
    if (area64 > std::numeric_limits<uint64_t>::max() / 3 || !checkedFloatSpan(area64 * 3, &chwNeed)) return -2;
    const size_t area = static_cast<size_t>(area64);
    const size_t dbOutLen = static_cast<size_t>(env->GetArrayLength(dbOut));
    if (static_cast<size_t>(env->GetArrayLength(chw)) < chwNeed ||
        dbOutLen < area ||
        static_cast<size_t>(env->GetArrayLength(maskOut)) < area) return -2;

    ForwardPools pools;

    ncnn::Mat inMat(inW, inH, 3);   // 矩形（resize_aspect pad256）：繞開正方形 832-992 crash 帶
    if (inMat.empty() || inMat.cstep < area) return -100;
    for (int c = 0; c < 3; c++) {
        env->GetFloatArrayRegion(chw, (jsize) (c * area), (jsize) area, inMat.channel(c));
        if (env->ExceptionCheck()) return -100;
    }

    ncnn::Mat db, mask;
    ncnn::Extractor ex = net->create_extractor();
    pools.configure(ex);
    if (ex.input("in0", inMat) != 0 || ex.extract("out0", db) != 0 || ex.extract("out1", mask) != 0) {
        return -3;
    }

    // 空輸出或打包/型別不符也回報。
    if (db.empty() || mask.empty() || db.w <= 0 || db.h <= 0 || db.c < 1 || db.elemsize != 4 || db.elempack != 1 ||
        mask.w <= 0 || mask.h <= 0 || mask.c < 1 || mask.elemsize != 4 || mask.elempack != 1) {
        return -1;
    }
    // ★ 防越界：db 緩衝＝2*inW*inH、mask 緩衝＝inW*inH（全解析上限，因 mask 半/全解析平台不定）。形狀不符或超出上限回 -4。
    const uint64_t dbPlane64 = static_cast<uint64_t>(db.w) * static_cast<uint64_t>(db.h);
    const uint64_t maskPlane64 = static_cast<uint64_t>(mask.w) * static_cast<uint64_t>(mask.h);
    size_t dbTotal = 0;
    size_t maskPlane = 0;
    if (db.dims < 1 || db.dims > 3 || db.d != 1 ||
        mask.dims < 1 || mask.dims > 3 || mask.d != 1 ||
        db.w != inW || db.h != inH ||
        dbPlane64 > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(db.c) ||
        !checkedFloatSpan(static_cast<uint64_t>(db.c) * dbPlane64, &dbTotal) ||
        dbTotal > 2 * area ||
        !sameMaskAspect(mask.w, mask.h, inW, inH) ||
        !checkedFloatSpan(maskPlane64, &maskPlane) ||
        maskPlane64 > area64 || mask.w > 9999 || mask.h > 9999) {
        return -4;
    }
    const size_t dbPlane = static_cast<size_t>(dbPlane64);
    if (db.cstep < dbPlane || mask.cstep < maskPlane) {
        return -4;
    }

    // db：全解析度、2 channel（ch0=logits、ch1 threshold-map 不用；呼叫端傳 1*area 時只搬 ch0，傳 2*area 時維持雙通道相容）。
    const int dbCopyChannels = (dbOutLen >= 2 * dbPlane && db.c >= 2) ? 2 : 1;
    for (int c = 0; c < dbCopyChannels; c++) {
        env->SetFloatArrayRegion(dbOut, (jsize) (c * dbPlane), (jsize) dbPlane, db.channel(c));
        if (env->ExceptionCheck()) return -100;
    }

    // mask：半解析度、1 channel。用 mat 實際尺寸複製（絕不假設 s*s，否則越界）。
    env->SetFloatArrayRegion(maskOut, 0, (jsize) maskPlane, mask.channel(0));
    if (env->ExceptionCheck()) return -100;

    return mask.w * 10000 + mask.h; // 回實際 mask 尺寸（半/全解析平台不定，Kotlin 解 mw=rc/10000 mh=rc%10000）
}

// 去字 AOT：in0=img[3,s,s]（[-1,1] holes-zeroed）+ in1=mask[1,s,s] → out0[3,s,s]（[-1,1]）。填 outArr[3*s*s]。
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_inpaintAotNative(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray img, jfloatArray mask, jint s, jfloatArray outArr) {
    if (!handle) return -1;
    ncnn::Net* net = (ncnn::Net*) handle;
    if (!img || !mask || !outArr) return -2;
    if (s <= 0) return -2;
    const uint64_t area64 = static_cast<uint64_t>(s) * static_cast<uint64_t>(s);
    size_t imgNeed = 0;
    if (area64 > std::numeric_limits<uint64_t>::max() / 3 || !checkedFloatSpan(area64 * 3, &imgNeed)) return -2;
    const size_t area = static_cast<size_t>(area64);
    if (static_cast<size_t>(env->GetArrayLength(img)) != imgNeed ||
        static_cast<size_t>(env->GetArrayLength(mask)) != area ||
        static_cast<size_t>(env->GetArrayLength(outArr)) != imgNeed) return -2;

    ForwardPools pools;
    ncnn::Mat imgMat(s, s, 3);
    ncnn::Mat maskMat(s, s, 1);
    if (imgMat.empty() || maskMat.empty() || imgMat.cstep < area || maskMat.cstep < area) return -100;
    // Copy directly to the native tensors: GetFloatArrayElements may allocate another full copy.
    for (int c = 0; c < 3; c++) {
        env->GetFloatArrayRegion(img, (jsize) (c * area), (jsize) area, imgMat.channel(c));
        if (env->ExceptionCheck()) return -100;
    }
    env->GetFloatArrayRegion(mask, 0, (jsize) area, maskMat.channel(0));
    if (env->ExceptionCheck()) return -100;

    ncnn::Mat out;
    ncnn::Extractor ex = net->create_extractor();
    pools.configure(ex);
    if (ex.input("in0", imgMat) != 0 || ex.input("in1", maskMat) != 0 || ex.extract("out0", out) != 0) return -3;
    if (out.empty() || out.dims != 3 || out.w != s || out.h != s || out.d != 1 || out.c != 3 ||
        out.elempack != 1 || out.elemsize != 4 || out.cstep < area) return -4;

    for (int c = 0; c < 3; c++) {
        env->SetFloatArrayRegion(outArr, (jsize) (c * area), (jsize) area, out.channel(c));
        if (env->ExceptionCheck()) return -100;
    }
    return 0;
}

// 通用抽取（人物分割等「後處理在 Kotlin」的模型）：in0=[c,h,w] → 依 outNames 逐一 extract，
// 各 blob 逐 channel 複製進 outs[i]（Java 陣列大小必須 == w*h*c，否則回 -2；extract 失敗回 -3）。
// ★ ncnn::Mat 每個 channel 有對齊 padding（cstep），不能整塊 memcpy，要 m.channel(c) 逐 channel 搬。
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_extractNative(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray chw, jint inW, jint inH, jint inC,
        jobjectArray outNames, jobjectArray outs) {
    if (!handle) return -1;
    ncnn::Net* net = (ncnn::Net*) handle;
    if (!chw || !outNames || !outs) return -2;
    if (inW <= 0 || inH <= 0 || inC <= 0) return -2;
    const uint64_t area64 = static_cast<uint64_t>(inW) * static_cast<uint64_t>(inH);
    size_t chwNeed = 0;
    if (area64 > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(inC) ||
        !checkedFloatSpan(area64 * static_cast<uint64_t>(inC), &chwNeed)) return -2;
    const size_t area = static_cast<size_t>(area64);
    if (static_cast<size_t>(env->GetArrayLength(chw)) < chwNeed) return -2;
    const int n = env->GetArrayLength(outNames);
    if (n < 0 || env->GetArrayLength(outs) < n) return -2;

    ForwardPools pools;

    ncnn::Mat inMat(inW, inH, inC);
    if (inMat.empty() || inMat.cstep < area) return -100;
    for (int c = 0; c < inC; c++) {
        env->GetFloatArrayRegion(chw, (jsize) ((size_t) c * area), (jsize) area, inMat.channel(c));
        if (env->ExceptionCheck()) return -100;
    }

    ncnn::Extractor ex = net->create_extractor();
    pools.configure(ex);
    if (ex.input("in0", inMat) != 0) return -3;
    for (int i = 0; i < n; i++) {
        jstring jname = (jstring) env->GetObjectArrayElement(outNames, i);
        if (env->ExceptionCheck()) return -100;
        if (!jname) return -2;
        const char* name = env->GetStringUTFChars(jname, nullptr);
        if (!name) {
            env->DeleteLocalRef(jname);
            return -100;
        }
        ncnn::Mat m;
        int rc = ex.extract(name, m);
        if (rc != 0) {
            LOGW("extract %s fail rc=%d", name, rc);
            env->ReleaseStringUTFChars(jname, name);
            env->DeleteLocalRef(jname);
            return -3;
        }
        if (m.empty() || m.dims < 1 || m.dims > 3 || m.d != 1 ||
            m.w <= 0 || m.h <= 0 || m.c <= 0 || m.elemsize != 4 || m.elempack != 1) {
            LOGW("extract %s bad blob dims=%d %dx%dx%dx%d elemsize=%zu pack=%d", name, m.dims, m.w, m.h, m.d, m.c, m.elemsize, m.elempack);
            env->ReleaseStringUTFChars(jname, name);
            env->DeleteLocalRef(jname);
            return -4;
        }
        jfloatArray arr = (jfloatArray) env->GetObjectArrayElement(outs, i);
        if (env->ExceptionCheck()) {
            env->ReleaseStringUTFChars(jname, name);
            env->DeleteLocalRef(jname);
            return -100;
        }
        const uint64_t plane64 = static_cast<uint64_t>(m.w) * static_cast<uint64_t>(m.h);
        size_t need = 0;
        if (plane64 > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(m.c) ||
            !checkedFloatSpan(plane64 * static_cast<uint64_t>(m.c), &need) ||
            m.cstep < static_cast<size_t>(plane64)) {
            LOGW("extract %s size overflow or cstep: blob %dx%dx%d cstep=%zu", name, m.w, m.h, m.c, m.cstep);
            env->ReleaseStringUTFChars(jname, name);
            if (arr) env->DeleteLocalRef(arr);
            env->DeleteLocalRef(jname);
            return -4;
        }
        const size_t plane = static_cast<size_t>(plane64);
        if (!arr || (size_t) env->GetArrayLength(arr) != need) {
            LOGW("extract %s size mismatch: blob %dx%dx%d=%zu java=%d", name, m.w, m.h, m.c, need, arr ? env->GetArrayLength(arr) : -1);
            env->ReleaseStringUTFChars(jname, name);
            if (arr) env->DeleteLocalRef(arr);
            env->DeleteLocalRef(jname);
            return -2;
        }
        env->ReleaseStringUTFChars(jname, name);
        for (int c = 0; c < m.c; c++) {
            env->SetFloatArrayRegion(arr, (jsize) ((size_t) c * plane), (jsize) plane, m.channel(c));
            if (env->ExceptionCheck()) {
                env->DeleteLocalRef(arr);
                env->DeleteLocalRef(jname);
                return -100;
            }
        }
        env->DeleteLocalRef(arr);
        env->DeleteLocalRef(jname);
    }
    return 0;
}

// 48px CTC OCR（parity/export_ocr_ncnn.py 的 blob 契約）：in0=[3,48,W]（(x−127.5)/127.5、右側白邊由 Kotlin 補）+
// in1=PE[T,320]（T=floor(W/4)−1；正弦表由 Kotlin 算好整張傳進來、這裡只讀前 T 列）→ out0=char_logits[T,D]。
// D=19264 一列列搬回 JVM 太重，這裡逐時步算 argmax 與 top-1 log_softmax（= v_max − log Σ exp(v − v_max)，同 Kotlin
// ORT 路徑的 ctcDecodeArr），只填 idx[T]、logp[T]；收合重複／查字表在 Kotlin。D 受安全上限（65536）與呼叫端
// maxVocab（dictionary.size）雙重約束，阻擋異常寬輸出導致的長時間 O(T*D) 與越界索引。回 T（>0）；-1 無 handle、
// -2 維度/容量或緩衝不合、-3 抽取失敗、-4 輸出形狀/詞彙寬不合、-5 非有限值、-100 原生配置/JNI 失敗。
static inline bool findFiniteRowArgmax(const float* row, int D, int* outBest, float* outBestV) {
#if defined(__aarch64__)
    if (D >= 8) {
        const uint32x4_t expMask = vdupq_n_u32(0x7F800000u);
        uint32x4_t bad0 = vdupq_n_u32(0u);
        uint32x4_t bad1 = vdupq_n_u32(0u);
        float32x4_t max0 = vld1q_f32(row);
        float32x4_t max1 = vld1q_f32(row + 4);
        bad0 = vorrq_u32(bad0, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(max0), expMask), expMask));
        bad1 = vorrq_u32(bad1, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(max1), expMask), expMask));
        int c = 8;
        for (; c + 8 <= D; c += 8) {
            const float32x4_t v0 = vld1q_f32(row + c);
            const float32x4_t v1 = vld1q_f32(row + c + 4);
            bad0 = vorrq_u32(bad0, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), expMask), expMask));
            bad1 = vorrq_u32(bad1, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), expMask), expMask));
            max0 = vmaxq_f32(max0, v0);
            max1 = vmaxq_f32(max1, v1);
        }
        if (vmaxvq_u32(vorrq_u32(bad0, bad1)) != 0u) return false;
        float maxVal = vmaxvq_f32(vmaxq_f32(max0, max1));
        for (; c < D; c++) {
            const float v = row[c];
            if (!std::isfinite(v)) return false;
            if (v > maxVal) maxVal = v;
        }
        const float32x4_t target = vdupq_n_f32(maxVal);
        int idx = 0;
        for (; idx + 4 <= D; idx += 4) {
            const uint32x4_t eq = vceqq_f32(vld1q_f32(row + idx), target);
            if (vmaxvq_u32(eq) != 0u) {
                for (int lane = 0; lane < 4; lane++) {
                    if (row[idx + lane] == maxVal) {
                        *outBest = idx + lane;
                        *outBestV = row[idx + lane];
                        return true;
                    }
                }
            }
        }
        for (; idx < D; idx++) {
            if (row[idx] == maxVal) {
                *outBest = idx;
                *outBestV = row[idx];
                return true;
            }
        }
    }
#endif
    float bestV = row[0];
    if (!std::isfinite(bestV)) return false;
    int best = 0;
    for (int c = 1; c < D; c++) {
        const float v = row[c];
        if (!std::isfinite(v)) return false;
        if (v > bestV) {
            bestV = v;
            best = c;
        }
    }
    *outBest = best;
    *outBestV = bestV;
    return true;
}

static jint ocrCtcImpl(
        JNIEnv* env, jlong handle,
        jfloatArray chw, jint w, jint h, jfloatArray pe, jint t, jint maxVocab,
        jintArray idxOut, jfloatArray logpOut, bool emittedOnly) {
    if (!handle) return -1;
    ncnn::Net* net = (ncnn::Net*) handle;
    constexpr int D_MODEL = 320;
    constexpr int MAX_T = 2048;
    constexpr int MAX_D = 65536;
    if (!chw || !pe || !idxOut || !logpOut) return -2;
    if (w <= 0 || h <= 0 || t <= 0 || t > MAX_T || maxVocab <= 0 || maxVocab > MAX_D) return -2;
    const uint64_t area64 = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    const uint64_t pe64 = static_cast<uint64_t>(t) * static_cast<uint64_t>(D_MODEL);
    size_t chwNeed = 0;
    size_t peNeed = 0;
    if (area64 > std::numeric_limits<uint64_t>::max() / 3 ||
        !checkedFloatSpan(area64 * 3, &chwNeed) ||
        !checkedFloatSpan(pe64, &peNeed)) return -2;
    const size_t area = static_cast<size_t>(area64);
    if (static_cast<size_t>(env->GetArrayLength(chw)) < chwNeed ||
        static_cast<size_t>(env->GetArrayLength(pe)) < peNeed ||
        env->GetArrayLength(idxOut) < t ||
        env->GetArrayLength(logpOut) < t) return -2;

    ForwardPools pools;

    ncnn::Mat inMat(w, h, 3);
    ncnn::Mat peMat(D_MODEL, t);                       // 2-D：w=320、h=T（c=1 無 cstep 問題、可整塊搬）
    if (inMat.empty() || peMat.empty() || inMat.cstep < area || peMat.total() < peNeed) return -100;
    // Copy only the required slice directly into native tensors without pinning/copying the whole 2.5 MiB PE table.
    for (int c = 0; c < 3; c++) {
        env->GetFloatArrayRegion(chw, (jsize) (c * area), (jsize) area, inMat.channel(c));
        if (env->ExceptionCheck()) return -100;
    }
    env->GetFloatArrayRegion(pe, 0, static_cast<jsize>(peNeed), (jfloat*) peMat.data);
    if (env->ExceptionCheck()) return -100;

    ncnn::Mat out;
    ncnn::Extractor ex = net->create_extractor();
    pools.configure(ex);
    if (ex.input("in0", inMat) != 0 || ex.input("in1", peMat) != 0 || ex.extract("out0", out) != 0) return -3;
    // out0 應為 2-D [T,D]（pnnx 去掉 batch）；容忍 c=1 的 3-D。elemsize 必須是 4（fp32）、elempack==1。
    const int vocabLimit = (maxVocab < MAX_D) ? maxVocab : MAX_D;
    if (out.empty() || !((out.dims == 2) || (out.dims == 3 && out.c == 1)) || out.d != 1 || out.h != t ||
        out.w <= 0 || out.w > vocabLimit || out.elemsize != 4 || out.elempack != 1) {
        LOGW("ocr out0 shape mismatch: dims=%d w=%d h=%d c=%d elemsize=%zu pack=%d expect h=%d w<=%d fp32",
             out.dims, out.w, out.h, out.c, out.elemsize, out.elempack, t, vocabLimit);
        return -4;
    }
    const int D = out.w;
    const uint64_t outTotal64 = static_cast<uint64_t>(t) * static_cast<uint64_t>(D);
    size_t outTotal = 0;
    if (!checkedFloatSpan(outTotal64, &outTotal) || out.total() < outTotal) {
        LOGW("ocr out0 storage mismatch: total=%zu expect>=%zu",
             out.total(), outTotal);
        return -4;
    }
    constexpr int CHUNK = 64;
    jint oiChunk[CHUNK];
    jfloat olChunk[CHUNK];
    int prevBest = 0;
    for (int baseTi = 0; baseTi < t; baseTi += CHUNK) {
        const int count = (t - baseTi < CHUNK) ? (t - baseTi) : CHUNK;
        for (int k = 0; k < count; k++) {
            const float* row = out.row(baseTi + k);
            int best = 0;
            float bestV = 0.0f;
            if (!findFiniteRowArgmax(row, D, &best, &bestV)) return -5;
            const bool computeLogp = !emittedOnly || (best != 0 && best != prevBest);
            prevBest = best;
            float lp = 0.0f;
            if (computeLogp) {
                double sum = 0.0;
                for (int c = 0; c < D; c++) sum += exp((double) (row[c] - bestV));
                lp = (jfloat) (-log(sum));
                if (!std::isfinite(sum) || !(sum > 0.0) || !std::isfinite(lp)) return -5;
            }
            oiChunk[k] = best;
            olChunk[k] = lp;
        }
        env->SetIntArrayRegion(idxOut, baseTi, count, oiChunk);
        if (env->ExceptionCheck()) return -100;
        env->SetFloatArrayRegion(logpOut, baseTi, count, olChunk);
        if (env->ExceptionCheck()) return -100;
    }
    return t;
}

extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_ocrCtcNative(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray chw, jint w, jint h, jfloatArray pe, jint t, jint maxVocab,
        jintArray idxOut, jfloatArray logpOut) {
    return ocrCtcImpl(env, handle, chw, w, h, pe, t, maxVocab, idxOut, logpOut, false);
}

extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_ocrCtcCollapsedNative(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray chw, jint w, jint h, jfloatArray pe, jint t, jint maxVocab,
        jintArray idxOut, jfloatArray logpOut, jboolean emittedOnly) {
    return ocrCtcImpl(env, handle, chw, w, h, pe, t, maxVocab, idxOut, logpOut, emittedOnly == JNI_TRUE);
}

// Aidoku V2 PP-OCRv6-Manga-Rec single-input top-4 CTC extractor:
//   in0 = [3, 48, W] (BGR normalized (px / 127.5) - 1, right-padded to >= 32)
//   out0 = [T, D] where T = (W + 3) / 8, D = 19055 (blank=0 + 19054 tokens, post-Softmax probabilities).
// Extracts top-4 (id, prob) per time step directly in native memory so the 19055-wide T*D matrix
// never crosses JNI, feeding both first-emission greedy CTC and MangaNGram 3-gram visual arbitration.
// Returns T (>0) on success; -1 invalid handle; -2 bad args/buffers; -3 forward fail;
// -4 output shape/vocab mismatch; -5 non-finite values; -100 native OOM / JNI exception.
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_ocrPpocrTop4Native(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray chw, jint w, jint h, jint t, jint maxVocab,
        jintArray topIdsOut, jfloatArray topProbsOut) {
    if (!handle) return -1;
    ncnn::Net* net = reinterpret_cast<ncnn::Net*>(handle);
    constexpr int TOP_K = 4;
    constexpr int MAX_T = 2048;
    constexpr int MAX_D = 65536;
    if (!chw || !topIdsOut || !topProbsOut) return -2;
    if (w <= 0 || h <= 0 || t <= 0 || t > MAX_T || maxVocab < TOP_K || maxVocab > MAX_D) return -2;
    const uint64_t area64 = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    const uint64_t ranked64 = static_cast<uint64_t>(t) * static_cast<uint64_t>(TOP_K);
    size_t chwNeed = 0;
    size_t rankedCount = 0;
    if (area64 > std::numeric_limits<uint64_t>::max() / 3 ||
        !checkedFloatSpan(area64 * 3, &chwNeed) ||
        !checkedFloatSpan(ranked64, &rankedCount)) return -2;
    const size_t area = static_cast<size_t>(area64);
    if (static_cast<size_t>(env->GetArrayLength(chw)) < chwNeed ||
        static_cast<size_t>(env->GetArrayLength(topIdsOut)) < rankedCount ||
        static_cast<size_t>(env->GetArrayLength(topProbsOut)) < rankedCount) return -2;

    ForwardPools pools;
    ncnn::Mat inMat(w, h, 3);
    if (inMat.empty() || inMat.cstep < area) return -100;
    for (int c = 0; c < 3; c++) {
        env->GetFloatArrayRegion(chw, static_cast<jsize>(c * area), static_cast<jsize>(area), inMat.channel(c));
        if (env->ExceptionCheck()) return -100;
    }

    ncnn::Mat out;
    ncnn::Extractor ex = net->create_extractor();
    pools.configure(ex);
    if (ex.input("in0", inMat) != 0 || ex.extract("out0", out) != 0) return -3;

    const int vocabLimit = (maxVocab < MAX_D) ? maxVocab : MAX_D;
    if (out.empty() || !((out.dims == 2) || (out.dims == 3 && out.c == 1)) || out.d != 1 || out.h != t ||
        out.w < TOP_K || out.w > vocabLimit || out.elemsize != 4 || out.elempack != 1) {
        LOGW("ppocr out0 shape mismatch: dims=%d w=%d h=%d c=%d elemsize=%zu pack=%d expect h=%d w in [4,%d]",
             out.dims, out.w, out.h, out.c, out.elemsize, out.elempack, t, vocabLimit);
        return -4;
    }
    const int D = out.w;
    const uint64_t outTotal64 = static_cast<uint64_t>(t) * static_cast<uint64_t>(D);
    size_t outTotal = 0;
    if (!checkedFloatSpan(outTotal64, &outTotal) || out.total() < outTotal) return -4;

    std::unique_ptr<jint[]> stagedIds(new (std::nothrow) jint[rankedCount]);
    std::unique_ptr<jfloat[]> stagedProbs(new (std::nothrow) jfloat[rankedCount]);
    if (!stagedIds || !stagedProbs) return -100;

    const float negInf = -std::numeric_limits<float>::infinity();
    for (int step = 0; step < t; step++) {
        const float* row = out.row(step);
        int topIds[TOP_K] = {-1, -1, -1, -1};
        float topVals[TOP_K] = {negInf, negInf, negInf, negInf};
        float minVal = row[0];
        float maxVal = row[0];
        double rowSum = 0.0;
        for (int c = 0; c < D; c++) {
            const float v = row[c];
            if (!std::isfinite(v)) return -5;
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
            rowSum += static_cast<double>(v);
            if (v > topVals[TOP_K - 1]) {
                int pos = TOP_K - 1;
                while (pos > 0 && v > topVals[pos - 1]) {
                    topVals[pos] = topVals[pos - 1];
                    topIds[pos] = topIds[pos - 1];
                    pos--;
                }
                topVals[pos] = v;
                topIds[pos] = c;
            }
        }
        if (topIds[TOP_K - 1] < 0) return -5;

        const bool isProbabilityRow = (minVal >= -1e-3f) && (maxVal <= 1.005f) && (std::fabs(rowSum - 1.0) <= 0.05);
        const size_t base = static_cast<size_t>(step) * static_cast<size_t>(TOP_K);
        if (isProbabilityRow) {
            for (int rank = 0; rank < TOP_K; rank++) {
                stagedIds[base + rank] = topIds[rank];
                const float clamped = (topVals[rank] < 0.0f) ? 0.0f : ((topVals[rank] > 1.0f) ? 1.0f : topVals[rank]);
                stagedProbs[base + rank] = clamped;
            }
        } else {
            double denom = 0.0;
            const float bestV = topVals[0];
            for (int c = 0; c < D; c++) {
                denom += std::exp(static_cast<double>(row[c] - bestV));
            }
            if (!std::isfinite(denom) || !(denom > 0.0)) return -5;
            for (int rank = 0; rank < TOP_K; rank++) {
                stagedIds[base + rank] = topIds[rank];
                const double p = std::exp(static_cast<double>(topVals[rank] - bestV)) / denom;
                if (!std::isfinite(p)) return -5;
                const float clamped = (p < 0.0) ? 0.0f : ((p > 1.0) ? 1.0f : static_cast<float>(p));
                stagedProbs[base + rank] = clamped;
            }
        }
    }

    env->SetIntArrayRegion(topIdsOut, 0, static_cast<jsize>(rankedCount), stagedIds.get());
    if (env->ExceptionCheck()) return -100;
    env->SetFloatArrayRegion(topProbsOut, 0, static_cast<jsize>(rankedCount), stagedProbs.get());
    if (env->ExceptionCheck()) return -100;
    return t;
}

// Aidoku V2 Stage S1 Koharu RF-DETR 648 two-stage single-Net forward (`koharu_rfdetr_648.ncnn.{param,bin}`):
//   Stage A: `in0` [3, 648, 648] -> `enc_mem` [2916, 256], `enc_prenorm` [2916, 256], `enc_scores` [2916]
//   Bridge:  exact top-300 two-stage proposal selection + 54x54 anchor gather
//   Stage B: `dec_mem` [2916, 256], `dec_prenorm` [300, 256], `dec_prop` [300, 4] -> `out0` [300, 4], `out1` [300, 5]
// Returns 0 on success; -1 invalid handle; -2 bad args/buffers; -3 forward fail; -4 shape mismatch; -5 non-finite; -100 OOM/JNI.
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_detectRfdetr648Native(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray chw, jfloatArray boxesOut, jfloatArray logitsOut) {
    if (!handle) return -1;
    ncnn::Net* net = reinterpret_cast<ncnn::Net*>(handle);
    if (!chw || !boxesOut || !logitsOut) return -2;

    constexpr int SIDE = 648;
    constexpr int GRID = 54;
    constexpr int TOKENS = GRID * GRID; // 2916
    constexpr int D_MODEL = 256;
    constexpr int QUERIES = 300;
    constexpr int BOX_DIM = 4;
    constexpr int CLS_DIM = 5;
    constexpr size_t AREA = static_cast<size_t>(SIDE) * static_cast<size_t>(SIDE);

    if (static_cast<size_t>(env->GetArrayLength(chw)) < 3 * AREA ||
        env->GetArrayLength(boxesOut) < QUERIES * BOX_DIM ||
        env->GetArrayLength(logitsOut) < QUERIES * CLS_DIM) return -2;

    ForwardPools pools;
    ncnn::Mat inMat(SIDE, SIDE, 3);
    if (inMat.empty() || inMat.cstep < AREA) return -100;
    for (int c = 0; c < 3; c++) {
        env->GetFloatArrayRegion(chw, static_cast<jsize>(c * AREA), static_cast<jsize>(AREA), inMat.channel(c));
        if (env->ExceptionCheck()) return -100;
    }

    ncnn::Mat mMem;
    ncnn::Mat mPre;
    ncnn::Mat mScores;
    {
        ncnn::Extractor ex1 = net->create_extractor();
        pools.configure(ex1);
        if (ex1.input("in0", inMat) != 0 ||
            ex1.extract("enc_mem", mMem) != 0 ||
            ex1.extract("enc_prenorm", mPre) != 0 ||
            ex1.extract("enc_scores", mScores) != 0) return -3;
    }

    auto valid2d = [](const ncnn::Mat& m, int expectW, int expectH) -> bool {
        return !m.empty() && ((m.dims == 2) || (m.dims == 3 && m.c == 1)) &&
               m.d == 1 && m.w == expectW && m.h == expectH &&
               m.elemsize == 4 && m.elempack == 1 &&
               m.total() >= static_cast<size_t>(expectW) * static_cast<size_t>(expectH);
    };
    const bool scoresOk = !mScores.empty() && mScores.d == 1 &&
                          mScores.elemsize == 4 && mScores.elempack == 1 &&
                          mScores.total() >= static_cast<size_t>(TOKENS) &&
                          ((mScores.dims == 1 && mScores.w == TOKENS) ||
                           (mScores.dims == 2 && mScores.w > 0 && mScores.h > 0 &&
                            static_cast<uint64_t>(mScores.w) * static_cast<uint64_t>(mScores.h) ==
                                static_cast<uint64_t>(TOKENS)));
    if (!valid2d(mMem, D_MODEL, TOKENS) || !valid2d(mPre, D_MODEL, TOKENS) || !scoresOk) {
        LOGW("rfdetr stage A shape mismatch: mem=(%d,%d,%d,%d) pre=(%d,%d,%d,%d) sc=(%d,%d,%d,%d)",
             mMem.dims, mMem.w, mMem.h, mMem.c, mPre.dims, mPre.w, mPre.h, mPre.c,
             mScores.dims, mScores.w, mScores.h, mScores.c);
        return -4;
    }

    const float* scores = reinterpret_cast<const float*>(mScores.data);
    int order[TOKENS];
    for (int i = 0; i < TOKENS; i++) {
        if (!std::isfinite(scores[i])) return -5;
        order[i] = i;
    }
    std::partial_sort(order, order + QUERIES, order + TOKENS, [scores](int a, int b) {
        return (scores[a] != scores[b]) ? (scores[a] > scores[b]) : (a < b);
    });

    ncnn::Mat selPre(D_MODEL, QUERIES);
    ncnn::Mat selProp(BOX_DIM, QUERIES);
    if (selPre.empty() || selProp.empty() ||
        selPre.total() < static_cast<size_t>(D_MODEL) * static_cast<size_t>(QUERIES) ||
        selProp.total() < static_cast<size_t>(BOX_DIM) * static_cast<size_t>(QUERIES)) return -100;
    for (int q = 0; q < QUERIES; q++) {
        const int idx = order[q];
        std::memcpy(selPre.row(q), mPre.row(idx), static_cast<size_t>(D_MODEL) * sizeof(float));
        const int y = idx / GRID;
        const int x = idx % GRID;
        const float gx = (static_cast<float>(x) + 0.5f) / static_cast<float>(GRID);
        const float gy = (static_cast<float>(y) + 0.5f) / static_cast<float>(GRID);
        float* pr = selProp.row(q);
        if (gx > 0.01f && gx < 0.99f && gy > 0.01f && gy < 0.99f) {
            pr[0] = gx;
            pr[1] = gy;
            pr[2] = 0.05f;
            pr[3] = 0.05f;
        } else {
            pr[0] = 0.0f;
            pr[1] = 0.0f;
            pr[2] = 0.0f;
            pr[3] = 0.0f;
        }
    }

    ncnn::Mat outBoxes;
    ncnn::Mat outLogits;
    {
        ncnn::Extractor ex2 = net->create_extractor();
        pools.configure(ex2);
        if (ex2.input("dec_mem", mMem) != 0 ||
            ex2.input("dec_prenorm", selPre) != 0 ||
            ex2.input("dec_prop", selProp) != 0 ||
            ex2.extract("out0", outBoxes) != 0 ||
            ex2.extract("out1", outLogits) != 0) return -3;
    }
    if (!valid2d(outBoxes, BOX_DIM, QUERIES) || !valid2d(outLogits, CLS_DIM, QUERIES)) {
        LOGW("rfdetr stage B shape mismatch: boxes=(%d,%d,%d,%d) logits=(%d,%d,%d,%d)",
             outBoxes.dims, outBoxes.w, outBoxes.h, outBoxes.c,
             outLogits.dims, outLogits.w, outLogits.h, outLogits.c);
        return -4;
    }

    float stagedBoxes[QUERIES * BOX_DIM];
    float stagedLogits[QUERIES * CLS_DIM];
    for (int q = 0; q < QUERIES; q++) {
        const float* br = outBoxes.row(q);
        for (int k = 0; k < BOX_DIM; k++) {
            if (!std::isfinite(br[k])) return -5;
            stagedBoxes[q * BOX_DIM + k] = br[k];
        }
        const float* lr = outLogits.row(q);
        for (int k = 0; k < CLS_DIM; k++) {
            if (!std::isfinite(lr[k])) return -5;
            stagedLogits[q * CLS_DIM + k] = lr[k];
        }
    }

    env->SetFloatArrayRegion(boxesOut, 0, QUERIES * BOX_DIM, stagedBoxes);
    if (env->ExceptionCheck()) return -100;
    env->SetFloatArrayRegion(logitsOut, 0, QUERIES * CLS_DIM, stagedLogits);
    if (env->ExceptionCheck()) return -100;
    return 0;
}

// Diagnostic addition only: existing ocrCtcNative and every production forward stay byte-identical.
// Additional headers required by this independent diagnostic entry:
#include <array>
#include <cstdint>
#include <memory>
#include <new>

static jint ocrTopKDiagnosticException(JNIEnv* env, const char* className, const char* message) {
    if (!env->ExceptionCheck()) {
        jclass klass = env->FindClass(className);
        if (klass != nullptr) {
            env->ThrowNew(klass, message);
            env->DeleteLocalRef(klass);
        }
    }
    return -100;
}

// K=8, T<=2048, D<=65536. Output metadata is [T,D,K]. No T*D buffer crosses JNI.
// -1 invalid handle; -2 bad input/output lengths/capacity; -3 forward/input failed;
// -4 unsupported output shape/vocabulary; -5 non-finite/invalid CTC numerics;
// -6 actual net thread-count mismatch; -100 pending Java exception (including allocation).
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_ocrCtcTopKDiagnosticNative(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray chw, jint w, jint h, jfloatArray pe, jint t, jint numThreads,
        jintArray idsOut, jfloatArray logpOut, jfloatArray blankLogpOut,
        jintArray greedyIdsOut, jfloatArray greedyLogpOut, jintArray shapeOut) {
    constexpr int K = 8;
    constexpr int PE_WIDTH = 320;
    constexpr int MAX_T = 2048;
    constexpr int MAX_W = 8199;
    constexpr int MAX_D = 65536;
    if (env->ExceptionCheck()) return -100;
    if (!handle) return -1;
    if (!chw || !pe || !idsOut || !logpOut || !blankLogpOut ||
        !greedyIdsOut || !greedyLogpOut || !shapeOut) return -2;
    if (h != 48 || w < 8 || w > MAX_W || t < 1 || t > MAX_T || w / 4 - 1 != t || numThreads < 1) return -2;
    const uint64_t area64 = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    const uint64_t chw64 = area64 * 3;
    const uint64_t pe64 = static_cast<uint64_t>(t) * PE_WIDTH;
    const uint64_t ranked64 = static_cast<uint64_t>(t) * K;
    const uint64_t maxJsize = static_cast<uint64_t>(std::numeric_limits<jsize>::max());
    const uint64_t maxFloats = static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(float));
    if (chw64 > maxJsize || pe64 > maxJsize || ranked64 > maxJsize ||
        chw64 > maxFloats || pe64 > maxFloats || ranked64 > maxFloats) return -2;
    if (static_cast<uint64_t>(env->GetArrayLength(chw)) != chw64 ||
        static_cast<uint64_t>(env->GetArrayLength(pe)) < pe64 ||
        static_cast<uint64_t>(env->GetArrayLength(idsOut)) != ranked64 ||
        static_cast<uint64_t>(env->GetArrayLength(logpOut)) != ranked64 ||
        env->GetArrayLength(blankLogpOut) != t || env->GetArrayLength(greedyIdsOut) != t ||
        env->GetArrayLength(greedyLogpOut) != t || env->GetArrayLength(shapeOut) != 3) return -2;
    if (env->ExceptionCheck()) return -100;
    ncnn::Net* net = reinterpret_cast<ncnn::Net*>(handle);
    if (net->opt.num_threads != clampThreadCount(numThreads)) return -6;

    // This target inherits -fno-exceptions from NCNN. New allocations use nothrow;
    // do not add try/catch or change the shared production target's compiler flags.
    {
        // Allocators precede ALL Mats/Extractor, so they are destroyed after every reference.
        ForwardPools pools;
        ncnn::Mat inMat(w, h, 3);
        ncnn::Mat peMat(PE_WIDTH, t);
        if (inMat.empty() || peMat.empty() || inMat.cstep < static_cast<size_t>(area64) || peMat.total() < pe64) {
            return ocrTopKDiagnosticException(env, "java/lang/OutOfMemoryError", "OCR diagnostic tensor allocation failed");
        }
        const size_t area = static_cast<size_t>(area64);
        for (int channel = 0; channel < 3; channel++) {
            env->GetFloatArrayRegion(
                    chw, static_cast<jsize>(channel * area), static_cast<jsize>(area), inMat.channel(channel));
            if (env->ExceptionCheck()) return -100;
        }
        env->GetFloatArrayRegion(pe, 0, static_cast<jsize>(pe64), reinterpret_cast<float*>(peMat.data));
        if (env->ExceptionCheck()) return -100;
        ncnn::Mat out;
        ncnn::Extractor ex = net->create_extractor();
        pools.configure(ex);
        if (ex.input("in0", inMat) != 0 || ex.input("in1", peMat) != 0 || ex.extract("out0", out) != 0) return -3;
        if (out.empty() || !((out.dims == 2) || (out.dims == 3 && out.c == 1)) || out.d != 1 ||
            out.h != t || out.w < K || out.w > MAX_D || out.elemsize != 4 || out.elempack != 1) return -4;
        const int D = out.w;
        const uint64_t logits64 = static_cast<uint64_t>(t) * static_cast<uint64_t>(D);
        if (logits64 > maxFloats || out.total() < logits64) return -4;
        const float* base = reinterpret_cast<const float*>(out.data);

        // Stage only bounded T*K and T values. Java output arrays are not published until all
        // rows have passed validation; JNI copy exceptions propagate and no result is returned.
        const size_t count = static_cast<size_t>(ranked64);
        std::unique_ptr<jint[]> ids(new (std::nothrow) jint[count]);
        std::unique_ptr<jfloat[]> logp(new (std::nothrow) jfloat[count]);
        std::unique_ptr<jfloat[]> blankLogp(new (std::nothrow) jfloat[static_cast<size_t>(t)]);
        std::unique_ptr<jint[]> greedyIds(new (std::nothrow) jint[static_cast<size_t>(t)]);
        std::unique_ptr<jfloat[]> greedyLogp(new (std::nothrow) jfloat[static_cast<size_t>(t)]);
        if (!ids || !logp || !blankLogp || !greedyIds || !greedyLogp) {
            return ocrTopKDiagnosticException(env, "java/lang/OutOfMemoryError", "OCR diagnostic allocation failed");
        }
        for (int step = 0; step < t; step++) {
            const float* row = base + static_cast<size_t>(step) * static_cast<size_t>(D);
            std::array<int, K> topIds{};
            std::array<float, K> topValues{};
            int filled = 0;
            int best = 0;
            float bestV = row[0];
            for (int c = 0; c < D; c++) {
                const float value = row[c];
                if (!std::isfinite(value)) return -5;
                // Identical ascending-ID/strict-'>' legacy argmax; stable insertion below is
                // independent and preserves ID ascending for exactly equal raw float logits.
                if (c > 0 && row[c] > bestV) { bestV = row[c]; best = c; }
                int position = 0;
                while (position < filled && !(value > topValues[position])) position++;
                if (position < K) {
                    const int last = filled < K ? filled : K - 1;
                    for (int rank = last; rank > position; rank--) {
                        topIds[rank] = topIds[rank - 1];
                        topValues[rank] = topValues[rank - 1];
                    }
                    topIds[position] = c;
                    topValues[position] = value;
                    if (filled < K) filled++;
                }
            }
            if (filled != K || topIds[0] != best) return -5;
            double sum = 0.0;
            // Preserve BOTH the D iteration order and float subtraction BEFORE double cast.
            for (int c = 0; c < D; c++) {
                const float shifted = row[c] - bestV;
                if (!std::isfinite(shifted)) return -5;
                sum += exp(static_cast<double>(shifted));
            }
            if (!std::isfinite(sum) || sum < 1.0) return -5;
            const double logSum = log(sum);
            // Keep the legacy expression verbatim: -log(1) is -0.0, while 0-log(1)
            // would be +0.0 and fail the required Float.toRawBits greedy parity.
            const jfloat legacy = static_cast<jfloat>(-log(sum));
            if (!std::isfinite(legacy)) return -5;
            greedyIds[step] = best;
            greedyLogp[step] = legacy;
            const size_t offset = static_cast<size_t>(step) * K;
            for (int rank = 0; rank < K; rank++) {
                ids[offset + rank] = topIds[rank];
                const jfloat score = rank == 0 ? legacy : static_cast<jfloat>(
                        static_cast<double>(row[topIds[rank]] - bestV) - logSum);
                if (!std::isfinite(score)) return -5;
                logp[offset + rank] = score;
            }
            blankLogp[step] = best == 0 ? legacy : static_cast<jfloat>(
                    static_cast<double>(row[0] - bestV) - logSum);
            if (!std::isfinite(blankLogp[step])) return -5;
        }
        env->SetIntArrayRegion(idsOut, 0, static_cast<jsize>(ranked64), ids.get());
        if (env->ExceptionCheck()) return -100;
        env->SetFloatArrayRegion(logpOut, 0, static_cast<jsize>(ranked64), logp.get());
        if (env->ExceptionCheck()) return -100;
        env->SetFloatArrayRegion(blankLogpOut, 0, t, blankLogp.get());
        if (env->ExceptionCheck()) return -100;
        env->SetIntArrayRegion(greedyIdsOut, 0, t, greedyIds.get());
        if (env->ExceptionCheck()) return -100;
        env->SetFloatArrayRegion(greedyLogpOut, 0, t, greedyLogp.get());
        if (env->ExceptionCheck()) return -100;
        const jint shape[3] = {t, D, K};
        env->SetIntArrayRegion(shapeOut, 0, 3, shape);
        if (env->ExceptionCheck()) return -100;
        return t;
    }
}

// Independent opt-in load observations. No production create/release body calls these helpers.
#include <malloc.h>
#include <time.h>
#include "c_api.h"

namespace {
constexpr size_t LOAD_DIAG_OPTIONS = 22;
constexpr size_t LOAD_DIAG_SAMPLE = 8 + LOAD_DIAG_OPTIONS;
constexpr size_t LOAD_DIAG_HEADER = 10;
constexpr size_t LOAD_DIAG_LONGS = LOAD_DIAG_HEADER + 6 * LOAD_DIAG_SAMPLE;
constexpr size_t RELEASE_DIAG_HEADER = 5;
constexpr size_t RELEASE_DIAG_LONGS = RELEASE_DIAG_HEADER + 2 * LOAD_DIAG_SAMPLE;
constexpr size_t OPTIONS_DIAG_HEADER = 3;
constexpr size_t OPTIONS_DIAG_LONGS = OPTIONS_DIAG_HEADER + LOAD_DIAG_OPTIONS;

void loadDiagnosticException(JNIEnv* env, const char* type, const char* message) {
    if (env->ExceptionCheck()) return;
    jclass klass = env->FindClass(type);
    if (klass != nullptr) {
        env->ThrowNew(klass, message);
        env->DeleteLocalRef(klass);
    }
}

bool loadDiagnosticOutput(JNIEnv* env, jlongArray output, size_t expected) {
    if (output != nullptr && env->GetArrayLength(output) == static_cast<jsize>(expected)) return true;
    loadDiagnosticException(env, "java/lang/IllegalArgumentException", "Invalid native load diagnostic output");
    return false;
}

class LoadDiagnosticUtf {
public:
    LoadDiagnosticUtf(JNIEnv* env, jstring source) : env_(env), source_(source), chars_(nullptr) {
        if (source == nullptr || env->GetStringLength(source) > 4096) {
            loadDiagnosticException(env, "java/lang/IllegalArgumentException", "Invalid diagnostic model path");
            return;
        }
        chars_ = env->GetStringUTFChars(source, nullptr);
    }
    ~LoadDiagnosticUtf() {
        if (chars_ != nullptr) env_->ReleaseStringUTFChars(source_, chars_);
    }
    LoadDiagnosticUtf(const LoadDiagnosticUtf&) = delete;
    LoadDiagnosticUtf& operator=(const LoadDiagnosticUtf&) = delete;
    const char* get() const { return chars_; }
private:
    JNIEnv* env_;
    jstring source_;
    const char* chars_;
};

jlong loadDiagnosticClock() {
    timespec value{};
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0;
    return static_cast<jlong>(value.tv_sec) * 1000000000LL + value.tv_nsec;
}

void loadDiagnosticOptions(jlong* out, const ncnn::Option& opt) {
    out[0] = opt.num_threads;
    out[1] = opt.openmp_blocktime;
    out[2] = opt.lightmode;
    out[3] = opt.use_winograd_convolution;
    out[4] = opt.use_winograd23_convolution;
    out[5] = opt.use_winograd43_convolution;
    out[6] = opt.use_winograd63_convolution;
    out[7] = opt.use_sgemm_convolution;
    out[8] = opt.use_packing_layout;
    out[9] = opt.use_fp16_packed;
    out[10] = opt.use_fp16_storage;
    out[11] = opt.use_fp16_arithmetic;
    out[12] = opt.use_bf16_storage;
    out[13] = opt.use_bf16_packed;
    out[14] = opt.use_int8_inference;
    out[15] = opt.use_int8_packed;
    out[16] = opt.use_int8_storage;
    out[17] = opt.use_int8_arithmetic;
    out[18] = opt.use_local_pool_allocator;
    out[19] = opt.use_mapped_model_loading;
    out[20] = opt.use_a53_a55_optimized_kernel;
    out[21] = opt.use_vulkan_compute;
}

void loadDiagnosticSample(jlong* out, jint stage, const ncnn::Net* net) {
    out[0] = stage;
    out[1] = loadDiagnosticClock();
    const struct mallinfo heap = mallinfo();
    out[3] = static_cast<jlong>(heap.uordblks);
    out[4] = static_cast<jlong>(heap.arena);
    out[5] = static_cast<jlong>(heap.hblkhd);
    out[6] = static_cast<jlong>(heap.fordblks);
    out[7] = net != nullptr ? 1 : 0;
    if (net != nullptr) loadDiagnosticOptions(out + 8, net->opt);
    out[2] = loadDiagnosticClock();
}

void loadDiagnosticVersions(jlong* out) {
    out[0] = 1;
    out[1] = NCNN_VERSION_NUMBER;
    out[2] = ncnn_version_number();
}
} // namespace

// Reports a direct backend construction with the same option rules. Existing production entry
// points stay separate so they perform no diagnostic allocation, branch, clock or heap sampling.
extern "C" JNIEXPORT jlong JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_createNetLoadDiagnosticNative(
        JNIEnv* env, jobject, jstring paramPath, jstring binPath, jint numThreads,
        jboolean fp16Storage, jboolean fp16Arith, jboolean useEx,
        jboolean disableWinograd, jlongArray output) {
    if (!loadDiagnosticOutput(env, output, LOAD_DIAG_LONGS)) return 0;
    if (numThreads < 0 || numThreads > 4096) {
        loadDiagnosticException(env, "java/lang/IllegalArgumentException", "Invalid diagnostic thread count");
        return 0;
    }
    LoadDiagnosticUtf param(env, paramPath);
    if (param.get() == nullptr || env->ExceptionCheck()) return 0;
    LoadDiagnosticUtf bin(env, binPath);
    if (bin.get() == nullptr || env->ExceptionCheck()) return 0;
    std::array<jlong, LOAD_DIAG_LONGS> data{};
    loadDiagnosticVersions(data.data());
    loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER, 1, nullptr);
    std::unique_ptr<ncnn::Net> net(new (std::nothrow) ncnn::Net());
    if (!net) {
        loadDiagnosticException(env, "java/lang/OutOfMemoryError", "Cannot allocate diagnostic Net");
        return 0;
    }
    loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER + LOAD_DIAG_SAMPLE, 2, net.get());
    net->opt.use_local_pool_allocator = false;
    if (useEx) {
        if (numThreads > 0) net->opt.num_threads = clampThreadCount(numThreads);
        if (!fp16Storage) {
            net->opt.use_fp16_packed = false;
            net->opt.use_fp16_storage = false;
            net->opt.use_bf16_storage = false;
        }
        if (!fp16Arith) net->opt.use_fp16_arithmetic = false;
    }
    if (disableWinograd) net->opt.use_winograd_convolution = false;
    loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER + 2 * LOAD_DIAG_SAMPLE, 3, net.get());
    const int paramResult = loadValidatedNcnnTextParam(net.get(), param.get());
    loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER + 3 * LOAD_DIAG_SAMPLE, 4, net.get());
    // Never call load_model after a load_param failure; match the production loader.
    int modelResult = std::numeric_limits<jint>::min();
    size_t sampleCount = 4;
    if (paramResult == 0) {
        modelResult = loadValidatedNcnnModelBin(net.get(), bin.get());
        loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER + sampleCount * LOAD_DIAG_SAMPLE, 5, net.get());
        sampleCount++;
    }
    const bool loaded = paramResult == 0 && modelResult == 0;
    data[3] = paramResult;
    data[4] = modelResult;
    data[6] = loaded ? 1 : 0;
    data[7] = useEx ? 1 : 0;
    data[8] = disableWinograd ? 1 : 0;
    if (!loaded) {
        net.reset();
        loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER + sampleCount * LOAD_DIAG_SAMPLE, 6, nullptr);
        sampleCount++;
    }
    data[5] = static_cast<jlong>(sampleCount);
    env->SetLongArrayRegion(output, 0, static_cast<jsize>(data.size()), data.data());
    // On a failed Java copy the Net remains owned here; no inaccessible pointer leaks.
    if (env->ExceptionCheck() || !loaded) return 0;
    return reinterpret_cast<jlong>(net.release());
}

extern "C" JNIEXPORT void JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_readNetOptionsDiagnosticNative(
        JNIEnv* env, jobject, jlong handle, jlongArray output) {
    if (!loadDiagnosticOutput(env, output, OPTIONS_DIAG_LONGS)) return;
    if (handle == 0) {
        loadDiagnosticException(env, "java/lang/IllegalArgumentException", "Cannot inspect a null Net");
        return;
    }
    std::array<jlong, OPTIONS_DIAG_LONGS> data{};
    loadDiagnosticVersions(data.data());
    loadDiagnosticOptions(data.data() + OPTIONS_DIAG_HEADER, reinterpret_cast<ncnn::Net*>(handle)->opt);
    env->SetLongArrayRegion(output, 0, static_cast<jsize>(data.size()), data.data());
}

extern "C" JNIEXPORT void JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_releaseNetLoadDiagnosticNative(
        JNIEnv* env, jobject, jlong handle, jlongArray output) {
    // Ownership is accepted immediately: even malformed output or Java exceptions delete once.
    std::unique_ptr<ncnn::Net> net(reinterpret_cast<ncnn::Net*>(handle));
    if (!loadDiagnosticOutput(env, output, RELEASE_DIAG_LONGS)) return;
    if (!net) {
        loadDiagnosticException(env, "java/lang/IllegalArgumentException", "Cannot release a null diagnostic Net");
        return;
    }
    std::array<jlong, RELEASE_DIAG_LONGS> data{};
    loadDiagnosticVersions(data.data());
    data[3] = 2;
    loadDiagnosticSample(data.data() + RELEASE_DIAG_HEADER, 7, net.get());
    net.reset();
    loadDiagnosticSample(data.data() + RELEASE_DIAG_HEADER + LOAD_DIAG_SAMPLE, 8, nullptr);
    env->SetLongArrayRegion(output, 0, static_cast<jsize>(data.size()), data.data());
}
