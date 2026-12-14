#include "cl-common.h"
#include "ops.h"

#include <CL/cl_ext.h>

#include <charconv>
#include <climits>
#include <fstream>
#include <mutex>

#ifdef GGML_OPENCL_USE_ADRENO_BIN_KERNELS
#ifdef _WIN32
#define KERNEL_LIB_NAME "adreno-opencl-kernels.dll"
#else
#define KERNEL_LIB_NAME "libadreno-opencl-kernels.so"
#endif // _WIN32
#endif // GGML_OPENCL_USE_ADRENO_BIN_KERNELS

#ifdef __linux__
#include <sched.h>
#endif

extern struct ggml_backend_device_i ggml_backend_opencl_device_i;
static ggml_backend_opencl_context * ggml_cl_init(ggml_backend_dev_t dev);
static bool ggml_opencl_is_device_supported(ggml_backend_dev_t dev);
static bool ggml_cl_compute_forward(ggml_backend_t backend, struct ggml_tensor * tensor);

// Parses a version string of form "XX.YY ". On an error returns ggml_cl_version with all zeroes.
static ggml_cl_version parse_cl_version(std::string_view str) {
    size_t major_str_begin = 0;
    size_t major_str_end   = str.find(".", major_str_begin);
    if (major_str_end == std::string::npos) {
        return {};
    }

    size_t minor_str_begin = major_str_end + 1;
    size_t minor_str_end   = str.find(" ", minor_str_begin);
    if (minor_str_end == std::string::npos) {
        return {};
    }

    cl_uint version_major;
    if (std::from_chars(str.data() + major_str_begin, str.data() + major_str_end, version_major).ec != std::errc{}) {
        return {};
    }

    cl_uint version_minor;
    if (std::from_chars(str.data() + minor_str_begin, str.data() + minor_str_end, version_minor).ec != std::errc{}) {
        return {};
    }
    return { version_major, version_minor };
}

// Returns OpenCL platform's version. On an error returns ggml_cl_version with all zeroes.
static ggml_cl_version get_opencl_platform_version(cl_platform_id platform) {
    size_t param_size;
    CL_CHECK(clGetPlatformInfo(platform, CL_PLATFORM_VERSION, 0, nullptr, &param_size));
    std::unique_ptr<char[]> param_storage(new char[param_size]);
    CL_CHECK(clGetPlatformInfo(platform, CL_PLATFORM_VERSION, param_size, param_storage.get(), nullptr));

    auto              param_value    = std::string_view(param_storage.get(), param_size);
    const std::string version_prefix = "OpenCL ";  // Suffix: "XX.YY <platform-specific-info>"
    if (param_value.find(version_prefix) != 0) {
        return {};
    }
    param_value.remove_prefix(version_prefix.length());
    return parse_cl_version(param_value);
}

// Return a version to use in OpenCL C compilation. On an error returns ggml_cl_version with all zeroes.
static ggml_cl_version get_opencl_device_version(cl_device_id device) {
    size_t param_size;
    if (clGetDeviceInfo(device, CL_DEVICE_VERSION, 0, nullptr, &param_size) != CL_SUCCESS || !param_size) {
        return {};
    }
    std::unique_ptr<char[]> param_storage(new char[param_size]);
    if (clGetDeviceInfo(device, CL_DEVICE_VERSION, param_size, param_storage.get(), nullptr) != CL_SUCCESS) {
        return {};
    }

    auto param_value = std::string_view(param_storage.get(), param_size);
    const std::string version_prefix = "OpenCL ";  // "OpenCL <major>.<minor> <device-specific-info>"
    if (param_value.find(version_prefix) != 0) {
        return {};
    }
    param_value.remove_prefix(version_prefix.length());
    return parse_cl_version(param_value);
}

static ggml_cl_version get_opencl_c_version(ggml_cl_version platform_version, cl_device_id device) {
    size_t param_size;

#if CL_TARGET_OPENCL_VERSION >= 300
    // CL_DEVICE_OPENCL_C_ALL_VERSIONS is an OpenCL 3.0 *device* query, so gating it on the
    // *platform* version is not enough: a 3.0 platform can expose 2.0 devices, where the
    // query returns CL_INVALID_VALUE and the old CL_CHECK aborted during backend init.
    // Gate on the device version, and treat a failure as "fall back to the legacy query"
    // rather than fatal -- a device may advertise 3.0 and still refuse the property.
    const ggml_cl_version device_version = get_opencl_device_version(device);
    if (platform_version.major >= 3 && device_version.major >= 3) {
        cl_int err = clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_ALL_VERSIONS, 0, nullptr, &param_size);
        if (err == CL_SUCCESS && param_size) {
            std::unique_ptr<cl_name_version[]> versions(new cl_name_version[param_size]);
            err = clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_ALL_VERSIONS, param_size, versions.get(), nullptr);
            if (err == CL_SUCCESS) {
                unsigned versions_count = param_size / sizeof(cl_name_version);

                cl_version version_max = 0;
                for (unsigned i = 0; i < versions_count; i++) {
                    version_max = std::max<cl_version>(versions[i].version, version_max);
                }

                return { CL_VERSION_MAJOR(version_max), CL_VERSION_MINOR(version_max) };
            }
        }
        // fall through to CL_DEVICE_OPENCL_C_VERSION below
    }
#else
    GGML_UNUSED(platform_version);
#endif  // CL_TARGET_OPENCL_VERSION >= 300

    if (clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_VERSION, 0, nullptr, &param_size) != CL_SUCCESS || !param_size) {
        return {};
    }

    std::unique_ptr<char[]> param_storage(new char[param_size]);
    if (clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_VERSION, param_size, param_storage.get(), nullptr) != CL_SUCCESS) {
        return {};
    }
    auto param_value = std::string_view(param_storage.get(), param_size);

    const std::string version_prefix = "OpenCL C ";  // Suffix: "XX.YY <platform-specific-info>"
    if (param_value.find(version_prefix) != 0) {
        return {};
    }
    param_value.remove_prefix(version_prefix.length());

    return parse_cl_version(param_value);
}

static ADRENO_GPU_GEN get_adreno_gpu_gen(const char *device_name) {
    if (strstr(device_name, "610") || strstr(device_name, "612") ||
        strstr(device_name, "613") || strstr(device_name, "615") ||
        strstr(device_name, "616") || strstr(device_name, "618") ||
        strstr(device_name, "619") || strstr(device_name, "620") ||
        strstr(device_name, "623") || strstr(device_name, "630") ||
        strstr(device_name, "640") ||
        strstr(device_name, "642") || strstr(device_name, "643") ||
        strstr(device_name, "644") || strstr(device_name, "650") ||
        strstr(device_name, "660") || strstr(device_name, "663") ||
        strstr(device_name, "680") || strstr(device_name, "685") ||
        strstr(device_name, "690")) {
        return ADRENO_GPU_GEN::A6X;
    }

    if (strstr(device_name, "730") ||
        strstr(device_name, "740") ||
        strstr(device_name, "750")) {
        return ADRENO_GPU_GEN::A7X;
    }

    if (strstr(device_name, "810") ||
        strstr(device_name, "830") ||
        strstr(device_name, "840") ||
        strstr(device_name, "850")) {
        return ADRENO_GPU_GEN::A8X;
    }

    if (strstr(device_name, "X1")) {
        return ADRENO_GPU_GEN::X1E;
    }

    if (strstr(device_name, "X2")) {
        return ADRENO_GPU_GEN::X2E;
    }

    return ADRENO_GPU_GEN::ADRENO_UNKNOWN;
}

static ggml_cl_compiler_version get_adreno_cl_compiler_version(const char *driver_version) {
    std::string driver_ver_str(driver_version);
    ADRENO_CL_COMPILER_TYPE type = ADRENO_CL_COMPILER_TYPE::E031;
    size_t compiler_ver_pos = driver_ver_str.find("E031");
    size_t compiler_ver_len = 13;
    size_t compiler_major_offset = 5;
    size_t compiler_minor_offset = 8;
    size_t compiler_patch_offset = 11;

    if (compiler_ver_pos == std::string::npos) {
        compiler_ver_pos = driver_ver_str.find("E17");
        if (compiler_ver_pos != std::string::npos) {
            type = ADRENO_CL_COMPILER_TYPE::E17;
            compiler_ver_len = 12;
            compiler_major_offset = 4;
            compiler_minor_offset = 7;
            compiler_patch_offset = 10;
        }
    }

    if (compiler_ver_pos == std::string::npos) {
        compiler_ver_pos = driver_ver_str.find("DX");
        if (compiler_ver_pos == std::string::npos) {
            return {};
        }
        type = ADRENO_CL_COMPILER_TYPE::DX;
        compiler_ver_len = 11;
        compiler_major_offset = 3;
        compiler_minor_offset = 6;
        compiler_patch_offset = 9;
    }

    std::string compiler_ver_str = driver_ver_str.substr(compiler_ver_pos, compiler_ver_len);
    int major = std::atoi(compiler_ver_str.substr(compiler_major_offset, 2).c_str());
    int minor = std::atoi(compiler_ver_str.substr(compiler_minor_offset, 2).c_str());
    int patch = std::atoi(compiler_ver_str.substr(compiler_patch_offset, 2).c_str());
    return { type, major, minor, patch };
}

#ifdef __linux__
// keep the queue's producer and consumer off a big.LITTLE CPU's little cores.
static bool ggml_cl_fast_cores(cpu_set_t * set) {
    struct fast_cores {
        cpu_set_t set;
        bool      ok;
    };

    static const fast_cores cached = [] {
        fast_cores res;
        CPU_ZERO(&res.set);

        long cap[CPU_SETSIZE] = {};
        int  n       = 0;
        long biggest = 0;

        for (int i = 0; i < CPU_SETSIZE; i++) {
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);

            std::ifstream f(path);
            long v = 0;
            if (!f || !(f >> v) || v <= 0) {
                break;
            }

            cap[n++] = v;
            biggest  = std::max(biggest, v);
        }

        for (int i = 0; i < n; i++) {
            // an empirical ratio
            if (3*cap[i] >= 2*biggest) {
                CPU_SET(i, &res.set);
            }
        }

        // Nothing to gain unless some core was actually left out.
        res.ok = CPU_COUNT(&res.set) > 0 && CPU_COUNT(&res.set) < n;
        return res;
    }();

    if (!cached.ok) {
        return false;
    }

    *set = cached.set;
    return true;
}

static bool ggml_cl_pin_cores_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_OPENCL_PIN_DRIVER_CORES");
        return !env || atoi(env) != 0;
    }();
    return enabled;
}

static bool ggml_cl_pin_current(cpu_set_t * prev_out) {
    cpu_set_t fast;
    cpu_set_t prev;
    if (!ggml_cl_pin_cores_enabled() || !ggml_cl_fast_cores(&fast) ||
        sched_getaffinity(0, sizeof(prev), &prev) != 0) {
        return false;
    }

    cpu_set_t target;
    CPU_ZERO(&target);
    for (int i = 0; i < CPU_SETSIZE; i++) {
        if (CPU_ISSET(i, &fast) && CPU_ISSET(i, &prev)) {
            CPU_SET(i, &target);
        }
    }

    // Nothing left to run on, or the thread is already confined to exactly these cores.
    if (CPU_COUNT(&target) == 0 || CPU_EQUAL(&target, &prev)) {
        return false;
    }

    if (sched_setaffinity(0, sizeof(target), &target) != 0) {
        return false;
    }

    *prev_out = prev;
    return true;
}

// Restore the caller's affinity before other backends run, unless keep is set.
struct ggml_cl_pin_self {
    cpu_set_t prev;
    bool      restore = false;

    explicit ggml_cl_pin_self(bool keep = false) { restore = ggml_cl_pin_current(&prev) && !keep; }

    ~ggml_cl_pin_self() {
        if (restore) {
            sched_setaffinity(0, sizeof(prev), &prev);
        }
    }
};

#else

// Non-trivial constructor, so the scoped local is not flagged by -Wunused-variable (an error under
// GGML_FATAL_WARNINGS).
struct ggml_cl_pin_self {
    explicit ggml_cl_pin_self(bool keep = false) { GGML_UNUSED(keep); }
};

#endif // __linux__

// Look for available and suitable devices.
static std::vector<ggml_backend_device> ggml_opencl_probe_devices(ggml_backend_reg * reg) {
    std::vector<ggml_backend_device> found_devices;

    struct cl_device;
    struct cl_platform {
        cl_platform_id id;
        unsigned number;
        char name[128];
        char vendor[128];
        struct cl_device * devices;
        unsigned n_devices;
        struct cl_device * default_device;
    };

    struct cl_device {
        struct cl_platform * platform;
        cl_device_id id;
        unsigned number;
        cl_device_type type;
        char name[128];
        char version[128];
    };

    enum { NPLAT = 16, NDEV = 16 };

    struct cl_platform platforms[NPLAT];
    unsigned n_platforms = 0;
    struct cl_device devices[NDEV];
    unsigned n_devices = 0;
    struct cl_device * default_device = NULL;
    unsigned           default_platform_number = 0;

    cl_platform_id platform_ids[NPLAT];
    if (clGetPlatformIDs(NPLAT, platform_ids, &n_platforms) != CL_SUCCESS) {
        GGML_LOG_ERROR("ggml_opencl: platform IDs not available.\n");
        return found_devices;
    }

    for (unsigned i = 0; i < n_platforms; i++) {
        struct cl_platform * p = &platforms[i];
        p->number = i;
        p->id = platform_ids[i];
        CL_CHECK(clGetPlatformInfo(p->id, CL_PLATFORM_NAME, sizeof(p->name), &p->name, NULL));
        CL_CHECK(clGetPlatformInfo(p->id, CL_PLATFORM_VENDOR, sizeof(p->vendor), &p->vendor, NULL));

        cl_device_id device_ids[NDEV];
        cl_int clGetDeviceIDsError = clGetDeviceIDs(p->id, CL_DEVICE_TYPE_ALL, NDEV, device_ids, &p->n_devices);
        if (clGetDeviceIDsError == CL_DEVICE_NOT_FOUND) {
            p->n_devices = 0;
        } else {
            CL_CHECK(clGetDeviceIDsError);
        }
        p->devices = p->n_devices > 0 ? &devices[n_devices] : NULL;
        p->default_device = NULL;

        for (unsigned j = 0; j < p->n_devices; j++) {
            struct cl_device * d = &devices[n_devices];
            d->number = n_devices++;
            d->id = device_ids[j];
            d->platform = p;
            CL_CHECK(clGetDeviceInfo(d->id, CL_DEVICE_NAME, sizeof(d->name), &d->name, NULL));
            CL_CHECK(clGetDeviceInfo(d->id, CL_DEVICE_TYPE, sizeof(d->type), &d->type, NULL));
            CL_CHECK(clGetDeviceInfo(d->id, CL_DEVICE_VERSION, sizeof(d->version), &d->version, NULL));

            if (p->default_device == NULL && d->type == CL_DEVICE_TYPE_GPU) {
                p->default_device = d;
            }
        }

        if (default_device == NULL && p->default_device != NULL) {
            default_device          = p->default_device;
            default_platform_number = i;
        }
    }

    if (n_devices == 0) {
        GGML_LOG_ERROR("ggml_opencl: could find any OpenCL devices.\n");
        return found_devices;
    }

    char *      user_platform_string = getenv("GGML_OPENCL_PLATFORM");
    char *      user_device_string   = getenv("GGML_OPENCL_DEVICE");
    int         user_platform_number = -1;
    int         user_device_number   = -1;
    cl_device * candidate_devices    = nullptr;
    unsigned    n_candidate_devices  = 0;

    unsigned n;
    if (user_platform_string != NULL && sscanf(user_platform_string, " %u", &n) == 1 && n < n_platforms) {
        user_platform_number = (int)n;
    }
    if (user_device_string != NULL && sscanf(user_device_string, " %u", &n) == 1 && n < n_devices) {
        user_device_number = (int)n;
    }
    if (user_platform_number != -1 && user_device_number != -1) {
        cl_platform* platform = &platforms[user_platform_number];
        if ((unsigned)user_device_number >= platform->n_devices) {
            GGML_LOG_ERROR("ggml_opencl: invalid device number %d\n", user_device_number);
            exit(1);
        }
        default_device      = &platform->devices[user_device_number];
        candidate_devices   = platform->devices;
        n_candidate_devices = platform->n_devices;
    } else {
        // Choose a platform by matching a substring.
        if (user_platform_number == -1 && user_platform_string != NULL && user_platform_string[0] != 0) {
            for (unsigned i = 0; i < n_platforms; i++) {
                struct cl_platform * p = &platforms[i];
                if (strstr(p->name, user_platform_string) != NULL ||
                    strstr(p->vendor, user_platform_string) != NULL) {
                    user_platform_number = (int)i;
                    break;
                }
            }
            if (user_platform_number == -1) {
                GGML_LOG_ERROR("ggml_opencl: no platform matching '%s' was found.\n", user_platform_string);
                exit(1);
            }
        }

        int                  platform_idx = user_platform_number != -1 ? user_platform_number : default_platform_number;
        struct cl_platform * p            = &platforms[platform_idx];
        candidate_devices                 = p->devices;
        n_candidate_devices               = p->n_devices;
        default_device                    = p->default_device;
        if (n_candidate_devices == 0) {
            GGML_LOG_ERROR("ggml_opencl: selected platform '%s' does not have any devices.\n", p->name);
            exit(1);
        }

        if (user_device_number == -1 && user_device_string != NULL && user_device_string[0] != 0) {
            for (unsigned i = 0; i < n_candidate_devices; i++) {
                struct cl_device * d = &candidate_devices[i];
                if (strstr(d->name, user_device_string) != NULL) {
                    user_device_number = d->number;
                    break;
                }
            }
            if (user_device_number == -1) {
                GGML_LOG_ERROR("ggml_opencl: no device matching '%s' was found.\n", user_device_string);
                exit(1);
            }
        }
        if (user_device_number != -1) {
            candidate_devices   = &devices[user_device_number];
            n_candidate_devices = 1;
            default_device      = &candidate_devices[0];
        }

        GGML_ASSERT(n_candidate_devices > 0);

        if (default_device == NULL) {
            default_device = &candidate_devices[0];
        }
    }

    GGML_ASSERT(n_candidate_devices != 0 && candidate_devices);

    // Put the default device in front.
    for (unsigned i = 1; i < n_candidate_devices; i++) {
        if (&candidate_devices[i] == default_device) {
            std::swap(candidate_devices[0], candidate_devices[i]);
            default_device = &candidate_devices[0];
            break;
        }
    }

    GGML_LOG_INFO("ggml_opencl: selected platform: '%s'\n", default_device->platform->name);

    std::vector<cl_device_id> device_ids;
    for (auto dev = candidate_devices, dev_end = candidate_devices + n_candidate_devices; dev != dev_end; dev++) {
        device_ids.push_back(dev->id);
    }

    cl_int                err;
    cl_context            shared_context;
    cl_context_properties properties[] = { (intptr_t) CL_CONTEXT_PLATFORM, (intptr_t) default_device->platform->id, 0 };

    {
        // Driver threads created here inherit the caller's affinity.
        ggml_cl_pin_self pin;
        CL_CHECK(
            (shared_context = clCreateContext(properties, device_ids.size(), device_ids.data(), NULL, NULL, &err), err));
    }

    for (auto dev = candidate_devices, dev_end = candidate_devices + n_candidate_devices; dev != dev_end; dev++) {
        GGML_LOG_INFO("\nggml_opencl: device: '%s (%s)'\n", dev->name, dev->version);

        auto dev_ctx = std::unique_ptr<ggml_backend_opencl_device_context>(new ggml_backend_opencl_device_context{
            /*.platform         =*/dev->platform->id,
            /*.platform_nane    =*/dev->platform->name,
            /*.device           =*/dev->id,
            /*.device_name      =*/dev->name,
            /*.device_type      =*/dev->type,
            /*.device_version   =*/dev->version,
            /*.backend_ctx      =*/nullptr,
            /*.buffer_type      =*/{},
            /*.context          =*/shared_context,
        });

        found_devices.push_back(ggml_backend_device{
            /* .iface   = */ ggml_backend_opencl_device_i,
            /* .reg     = */ reg,
            /* .context = */ dev_ctx.get(),
        });

        if (!ggml_opencl_is_device_supported(&found_devices.back())) {
            found_devices.pop_back();
            GGML_LOG_WARN("ggml_opencl: drop unsupported device '%s'.\n", dev->name);
            continue;
        }

        g_ggml_backend_opencl_dev_ctxs.push_back(std::move(dev_ctx));
    }

    if (found_devices.size()) {
        auto * dev_ctx = static_cast<ggml_backend_opencl_device_context *>(found_devices.front().context);
        GGML_LOG_INFO("ggml_opencl: default device: '%s (%s)'\n", dev_ctx->device_name.c_str(),
                      dev_ctx->device_version.c_str());

        if (dev_ctx->device_type != CL_DEVICE_TYPE_GPU) {
            GGML_LOG_WARN("ggml_opencl: warning, the default device is not a GPU: '%s'.\n",
                          dev_ctx->device_name.c_str());
        }
    }

    return found_devices;
}

static void ggml_opencl_print_backend_info(ggml_backend_opencl_device_context * dev_ctx) {
    GGML_ASSERT(dev_ctx);
    GGML_ASSERT(dev_ctx->backend_ctx);

    auto * backend_ctx = dev_ctx->backend_ctx;

    GGML_LOG_INFO("ggml_opencl: OpenCL device: %s\n",
        backend_ctx->device_name.c_str());
    GGML_LOG_INFO("ggml_opencl: OpenCL driver: %s\n",
        backend_ctx->driver_version.c_str());
    GGML_LOG_INFO("ggml_opencl: vector subgroup broadcast support: %s\n",
        backend_ctx->has_vector_subgroup_broadcast ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: subgroup shuffle support: %s\n",
        backend_ctx->has_subgroup_shuffle ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: device FP16 support: %s\n",
        backend_ctx->fp16_support ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: khr dot product support: %s\n",
        backend_ctx->has_integer_dot ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: mem base addr align: %zu\n",
        backend_ctx->alignment);
    GGML_LOG_INFO("ggml_opencl: global mem size: %zu MB\n",
        backend_ctx->global_mem_size/1024/1024);
    GGML_LOG_INFO("ggml_opencl: max mem alloc size: %zu MB\n",
        backend_ctx->max_alloc_size/1024/1024);
    GGML_LOG_INFO("ggml_opencl: device max image buffer size (pixels): %zu\n",
        backend_ctx->image_max_buffer_size);
    GGML_LOG_INFO("ggml_opencl: device max image2d size: %zu x %zu\n",
        backend_ctx->image2d_max_width, backend_ctx->image2d_max_height);
    GGML_LOG_INFO("ggml_opencl: device max workgroup size: %zu\n",
        backend_ctx->max_workgroup_size);
    GGML_LOG_INFO("ggml_opencl: SVM coarse grain buffer support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: SVM fine grain buffer support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_FINE_GRAIN_BUFFER ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: SVM fine grain system support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: SVM atomics support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_ATOMICS ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: cl_qcom_subgroup_shuffle support: %s\n",
        backend_ctx->has_qcom_subgroup_shuffle ? "true" : "false");

    // Print out configurations
#ifdef GGML_OPENCL_SOA_Q
    GGML_LOG_INFO("ggml_opencl: flattening quantized weights representation as struct of arrays (GGML_OPENCL_SOA_Q)\n");
#endif // GGML_OPENCL_SOA_Q

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_LOG_INFO("ggml_opencl: using kernels optimized for Adreno (GGML_OPENCL_USE_ADRENO_KERNELS)\n");
    if (backend_ctx->adreno_xmem_gemm_enabled) {
        GGML_LOG_INFO("ggml_opencl: Adreno xmem F16xF32 GEMM enabled (temporary weight prepack)\n");
    }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

    if (backend_ctx->adreno_use_large_buffer) {
        if (!backend_ctx->adreno_has_large_buffer) {
            GGML_LOG_INFO("ggml_opencl: Adreno large buffer requested but not supported by driver, will use regular buffer\n");
            backend_ctx->adreno_use_large_buffer = false;
        } else {
            GGML_LOG_INFO("ggml_opencl: Adreno large buffer enabled\n");
        }
    }

    if (dev_ctx->opfilter) {
        // for information only, the actual regex object is created in ggml_opencl_is_device_supported
        GGML_LOG_INFO("ggml_opencl: opfilter regex = \"%s\"\n", dev_ctx->opfilter_str.c_str());
    }

#ifdef GGML_OPENCL_PROFILING
    GGML_LOG_INFO("ggml_opencl: OpenCL profiling enabled\n");
#endif
}

// Subgroup size of a trivial kernel for a 64-wide work-group, 0 on failure.
static size_t ggml_opencl_get_subgroup_size(ggml_backend_opencl_device_context * dev_ctx, const ggml_cl_version & opencl_c_version) {
    size_t subgroup_size = 0;
#if CL_TARGET_OPENCL_VERSION >= 210
    const char * src = "kernel void kernel_probe(global int * dst) { dst[get_global_id(0)] = 0; }";
    const std::string opts = "-cl-std=CL" + std::to_string(opencl_c_version.major) + "." + std::to_string(opencl_c_version.minor);
    cl_int err;
    cl_program prog = clCreateProgramWithSource(dev_ctx->context, 1, &src, nullptr, &err);
    if (err != CL_SUCCESS) {
        return 0;
    }
    if (clBuildProgram(prog, 1, &dev_ctx->device, opts.c_str(), nullptr, nullptr) == CL_SUCCESS) {
        cl_kernel kernel = clCreateKernel(prog, "kernel_probe", &err);
        if (err == CL_SUCCESS) {
            const size_t local_work_size[] = { 64 };
            if (clGetKernelSubGroupInfo(kernel, dev_ctx->device, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE,
                    sizeof(local_work_size), local_work_size, sizeof(subgroup_size), &subgroup_size, nullptr) != CL_SUCCESS) {
                subgroup_size = 0;
            }
            clReleaseKernel(kernel);
        }
    }
    clReleaseProgram(prog);
#else
    GGML_UNUSED(dev_ctx);
    GGML_UNUSED(opencl_c_version);
#endif
    return subgroup_size;
}

// check if device should be accepted
static bool ggml_opencl_is_device_supported(ggml_backend_dev_t dev) {
    GGML_ASSERT(dev);
    GGML_ASSERT(dev->context);

    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) dev->context;
    GGML_ASSERT(dev_ctx->platform);
    GGML_ASSERT(dev_ctx->device);

    if (strstr(dev_ctx->device_name.c_str(), "Adreno") ||
        strstr(dev_ctx->device_name.c_str(), "Qualcomm") ||
        strstr(dev_ctx->device_version.c_str(), "Adreno")) {
        dev_ctx->gpu_family = GPU_FAMILY::ADRENO;

        // Usually device version contains the detailed device name
        dev_ctx->adreno_gen = get_adreno_gpu_gen(dev_ctx->device_version.c_str());
        if (dev_ctx->adreno_gen == ADRENO_GPU_GEN::ADRENO_UNKNOWN) {
            dev_ctx->adreno_gen = get_adreno_gpu_gen(dev_ctx->device_name.c_str());
        }
    } else if (strstr(dev_ctx->device_name.c_str(), "Intel")) {
        dev_ctx->gpu_family = GPU_FAMILY::INTEL;
    } else {
        // other GPUs run the generic kernels if they pass the hardware checks below; they are reported as integrated GPUs
        // (ggml_backend_opencl_device_get_type), so llama uses them by default only when no backend offers a GPU
        if (getenv("GGML_OPENCL_DISABLE_GENERIC_GPUS") != nullptr) {
            GGML_LOG_INFO("ggml_opencl: GPU '%s' refused (GGML_OPENCL_DISABLE_GENERIC_GPUS)\n", dev_ctx->device_name.c_str());
            dev_ctx->gpu_family = GPU_FAMILY::UNKNOWN;
            return false;
        }
        dev_ctx->gpu_family = strstr(dev_ctx->device_name.c_str(), "Mali") != nullptr ? GPU_FAMILY::MALI : GPU_FAMILY::GENERIC;
    }

    ggml_cl_version platform_version = get_opencl_platform_version(dev_ctx->platform);

    // Check device OpenCL version, OpenCL 2.0 or above is required
    ggml_cl_version opencl_c_version = get_opencl_c_version(platform_version, dev_ctx->device);
    if (opencl_c_version.major < 2) {
        GGML_LOG_WARN("ggml_opencl: OpenCL 2.0 or above is required\n");
        return false;
    }

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (dev_ctx->gpu_family != GPU_FAMILY::ADRENO) {
        GGML_LOG_WARN("ggml_opencl: Adreno-specific kernels should not be enabled for non-Adreno GPUs; "
            "run on an Adreno GPU or recompile with CMake option `-DGGML_OPENCL_USE_ADRENO_KERNELS=OFF`\n");
        return false;
    }
#endif

    size_t ext_str_size;
    CL_CHECK(clGetDeviceInfo(dev_ctx->device, CL_DEVICE_EXTENSIONS, 0, NULL, &ext_str_size));

    std::vector<char> ext_buffer(ext_str_size + 1);
    CL_CHECK(clGetDeviceInfo(dev_ctx->device, CL_DEVICE_EXTENSIONS, ext_str_size, ext_buffer.data(), NULL));
    ext_buffer[ext_str_size] = '\0';

    // Check if ext_buffer contains cl_khr_fp16
    bool fp16_support = strstr(ext_buffer.data(), "cl_khr_fp16") != NULL;
    if (!fp16_support) {
        GGML_LOG_WARN("ggml_opencl: device does not support FP16\n");
        return false;
    }

    // If OpenCL 3.0 is supported, then check for cl_khr_subgroups, which becomes
    // optional in OpenCL 3.0 (cl_khr_subgroup is mandatory in OpenCL 2.x)
    if (opencl_c_version.major == 3 && strstr(ext_buffer.data(), "cl_khr_subgroups") == NULL &&
        strstr(ext_buffer.data(), "cl_intel_subgroups") == NULL) {
        GGML_LOG_WARN("ggml_opencl: device does not support subgroups (cl_khr_subgroups or cl_intel_subgroups) "
            "(note that subgroups is an optional feature in OpenCL 3.0)\n");
        return false;
    }

    // GPUs without vendor kernels here run the 16-wide Intel kernel variants, so their subgroups must be 16 wide
    // (Mali Bifrost has 4 or 8-wide subgroups)
    if (ggml_cl_sg16_family(dev_ctx->gpu_family)) {
        const size_t subgroup_size = ggml_opencl_get_subgroup_size(dev_ctx, opencl_c_version);
        if (subgroup_size != 16) {
            GGML_LOG_WARN("ggml_opencl: GPU with subgroup size %zu is not supported, 16 is required\n", subgroup_size);
            return false;
        }
        // their launches take a global size that the local size need not divide (ggml_cl_clamp_local_size only handles a
        // local size above the global size): non-uniform work-groups, mandatory in OpenCL 2.x and optional in 3.0
#if CL_TARGET_OPENCL_VERSION >= 300
        cl_bool non_uniform = CL_TRUE;
        if (opencl_c_version.major >= 3 &&
            (clGetDeviceInfo(dev_ctx->device, CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT, sizeof(non_uniform), &non_uniform, NULL) != CL_SUCCESS ||
             !non_uniform)) {
            GGML_LOG_WARN("ggml_opencl: GPU without non-uniform work-groups is not supported\n");
            return false;
        }
#endif
    }

    cl_bool unified = CL_FALSE;
    dev_ctx->host_unified_memory = clGetDeviceInfo(dev_ctx->device, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, NULL) == CL_SUCCESS && unified;

    clGetDeviceInfo(dev_ctx->device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(size_t), &dev_ctx->global_mem_size, NULL);

    cl_uint base_align_in_bits = 0;
    cl_int err = clGetDeviceInfo(dev_ctx->device, CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(cl_uint), &base_align_in_bits, NULL);
    if (err != CL_SUCCESS || base_align_in_bits == 0 || base_align_in_bits % 8u != 0) {
        GGML_LOG_WARN("ggml_opencl: invalid device memory base address alignment (err=%d, bits=%u)\n",
            err, base_align_in_bits);
        return false;
    }
    dev_ctx->alignment = base_align_in_bits / 8u;

    cl_ulong max_alloc_size = 0;
    err = clGetDeviceInfo(dev_ctx->device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(cl_ulong), &max_alloc_size, NULL);
    if (err != CL_SUCCESS || max_alloc_size == 0) {
        GGML_LOG_WARN("ggml_opencl: invalid device max mem alloc size (err=%d, size=%llu)\n",
            err, (unsigned long long) max_alloc_size);
        return false;
    }
    dev_ctx->max_alloc_size = (size_t) std::min<cl_ulong>(max_alloc_size, std::numeric_limits<size_t>::max());

    const char * str_opfilter = getenv("GGML_OPENCL_OPFILTER");
    if (str_opfilter) {
        dev_ctx->opfilter_str = str_opfilter;
        dev_ctx->opfilter = new std::regex(str_opfilter, std::regex_constants::icase);
    }

    return true;
}

// Initialize device if it is supported (returns nullptr if it is not).
static ggml_backend_opencl_context * ggml_cl_init(ggml_backend_dev_t dev) {
    GGML_ASSERT(dev);
    GGML_ASSERT(dev->context);

    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) dev->context;
    GGML_ASSERT(dev_ctx->platform);
    GGML_ASSERT(dev_ctx->device);

    if (dev_ctx->backend_ctx) {
        return dev_ctx->backend_ctx;
    }

    auto backend_ctx        = std::make_unique<ggml_backend_opencl_context>();
    backend_ctx->device     = dev_ctx->device;
    backend_ctx->gpu_family = GPU_FAMILY::UNKNOWN;

    // ref_count get increased in ggml_backend_opencl_device_init
    // This function is also used to retrieve backend context, so we don't want
    // to increase ref_count for each call. We only want to increase ref_count
    // when the associated device is initialized
    backend_ctx->ref_count  = 0;

    backend_ctx->gpu_family = dev_ctx->gpu_family;
    backend_ctx->adreno_gen = dev_ctx->adreno_gen;
    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {
        ggml_cl_init_fa_dims_table();

        // Use wave size of 64 for all Adreno GPUs.
        backend_ctx->adreno_wave_size = 64;
    }

    // Populate backend device name
    backend_ctx->device_name = dev_ctx->device_name;

    // A local ref of cl_device_id for convenience
    cl_device_id device = backend_ctx->device;

    ggml_cl_version platform_version = get_opencl_platform_version(dev_ctx->platform);
    ggml_cl_version opencl_c_version = get_opencl_c_version(platform_version, device);

    backend_ctx->platform_version = platform_version;
    backend_ctx->opencl_c_version = opencl_c_version;

    // Check driver version
    size_t driver_version_str_size;
    CL_CHECK(clGetDeviceInfo(device, CL_DRIVER_VERSION, 0, NULL, &driver_version_str_size));
    std::vector<char> driver_version(driver_version_str_size + 1);
    CL_CHECK(clGetDeviceInfo(device, CL_DRIVER_VERSION, driver_version_str_size, driver_version.data(), NULL));
    driver_version[driver_version_str_size] = '\0';
    backend_ctx->driver_version = driver_version.data();

    backend_ctx->adreno_cl_compiler_version = get_adreno_cl_compiler_version(driver_version.data());
    backend_ctx->has_vector_subgroup_broadcast =
        (backend_ctx->adreno_cl_compiler_version.type == E031 && backend_ctx->adreno_cl_compiler_version.major >= 47) ||
        (backend_ctx->adreno_cl_compiler_version.type == DX   && backend_ctx->adreno_cl_compiler_version.major >= 17) ||
        (backend_ctx->adreno_cl_compiler_version.type == E17);

    // The q6_K flat mul_mat miscompile is a defect of the older E031 compilers, not a
    // property of any GPU generation: it reproduces on E031.38 (Adreno 642L) and E031.41
    // (Adreno 740) and is fixed by E031.45 (Adreno 619). Gate on the compiler so parts
    // that do not need the workarounds do not pay for them. The explicit type check is
    // required: newer_than_or_same() is false for every non-E031 compiler, so negating it
    // alone would enable the workarounds on E17/DX. The parsed version of a driver that is
    // not Adreno's is all zeros with type E031, so the family has to be checked as well.
    backend_ctx->q6_k_flat_old_compiler =
        backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
        backend_ctx->adreno_cl_compiler_version.type == E031 &&
        !backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 45, 0, 0);

    size_t ext_str_size;
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, 0, NULL, &ext_str_size));
    std::vector<char> ext_buffer(ext_str_size + 1);
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, ext_str_size, ext_buffer.data(), NULL));
    ext_buffer[ext_str_size] = '\0'; // ensure it is null terminated

    // check support for qcom_subgroup_shuffle
    if (strstr(ext_buffer.data(), "cl_qcom_subgroup_shuffle") != NULL) {
        backend_ctx->has_qcom_subgroup_shuffle = true;
    }

    // Check if ext_buffer contains cl_khr_fp16
    backend_ctx->fp16_support = strstr(ext_buffer.data(), "cl_khr_fp16") != NULL;

    // check Adreno large buffer support
    backend_ctx->adreno_has_large_buffer = strstr(ext_buffer.data(), "cl_qcom_large_buffer") != NULL;

    // subgroup shuffle support (N_SPLIT>1 FA kernel)
    backend_ctx->has_qcom_subgroup_shuffle = strstr(ext_buffer.data(), "cl_qcom_subgroup_shuffle") != NULL;
    backend_ctx->has_khr_subgroup_shuffle = strstr(ext_buffer.data(), "cl_khr_subgroup_shuffle") != NULL;
    backend_ctx->has_khr_subgroup_clustered_reduce = strstr(ext_buffer.data(), "cl_khr_subgroup_clustered_reduce") != NULL;
    backend_ctx->has_subgroup_shuffle = backend_ctx->has_khr_subgroup_shuffle || backend_ctx->has_qcom_subgroup_shuffle;

    // check for cl_khr_integer_dot_product
    // cl_qcom_dot_product8 uses signed * unsigned
    // while cl_khr_integer_dot_product uses signed * signed -- we stick with khr for now
    backend_ctx->has_integer_dot =
        strstr(ext_buffer.data(), "cl_khr_integer_dot_product") != NULL;
#ifdef CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_4x8BIT_PACKED_KHR
    // the few-token q8 kernels (mul_mv_q8_ncol.cl) take signed 4x8-bit packed dot products where the device has them in the
    // packed form and accelerates them
    if (strstr(ext_buffer.data(), "cl_khr_integer_dot_product") != NULL) {
        cl_device_integer_dot_product_capabilities_khr caps = 0;
        cl_device_integer_dot_product_acceleration_properties_khr acc = {};
        backend_ctx->has_integer_dot_s8 =
            clGetDeviceInfo(device, CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR, sizeof(caps), &caps, NULL) == CL_SUCCESS &&
            (caps & CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR) &&
            clGetDeviceInfo(device, CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_4x8BIT_PACKED_KHR, sizeof(acc), &acc, NULL) == CL_SUCCESS &&
            acc.signed_accelerated;
    }
#endif
    backend_ctx->has_arm_matrix_multiply = strstr(ext_buffer.data(), "cl_arm_matrix_multiply") != NULL;
    {
        cl_bool images = CL_FALSE;
        backend_ctx->image_support = clGetDeviceInfo(device, CL_DEVICE_IMAGE_SUPPORT, sizeof(images), &images, NULL) == CL_SUCCESS && images;
        // the image paths (fp16 GEMM activations, the host buffer, flash attention) write and read 2D CL_RGBA / CL_HALF_FLOAT
        // images: the format must be listed for read-write 2D images
        cl_uint n_formats = 0;
        if (backend_ctx->image_support &&
            clGetSupportedImageFormats(dev_ctx->context, CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE2D, 0, NULL, &n_formats) == CL_SUCCESS) {
            std::vector<cl_image_format> formats(n_formats);
            backend_ctx->image_support = n_formats > 0 &&
                clGetSupportedImageFormats(dev_ctx->context, CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE2D, n_formats, formats.data(), NULL) == CL_SUCCESS &&
                std::any_of(formats.begin(), formats.end(), [](const cl_image_format & f) {
                    return f.image_channel_order == CL_RGBA && f.image_channel_data_type == CL_HALF_FLOAT;
                });
        } else {
            backend_ctx->image_support = false;
        }
        if (images && !backend_ctx->image_support) {
            GGML_LOG_WARN("ggml_opencl: no read-write CL_RGBA / CL_HALF_FLOAT 2D images, the image paths are off\n");
        }
    }
    if (strstr(ext_buffer.data(), "cl_arm_scheduling_controls") != NULL) {
        // CL_DEVICE_SCHEDULING_CONTROLS_CAPABILITIES_ARM and CL_DEVICE_SCHEDULING_REGISTER_ALLOCATION_ARM
        cl_bitfield caps = 0;
        if (clGetDeviceInfo(device, 0x41E4, sizeof(caps), &caps, NULL) == CL_SUCCESS && (caps & (1 << 4)) != 0) {
            // the kernels ask for 64 registers per work-item: it must be one of the values the driver lists
            // (CL_DEVICE_SUPPORTED_REGISTER_ALLOCATIONS_ARM, an array of cl_uint)
            size_t size = 0;
            if (clGetDeviceInfo(device, 0x41EB, 0, NULL, &size) == CL_SUCCESS && size >= sizeof(cl_uint)) {
                std::vector<cl_uint> allocs(size / sizeof(cl_uint));
                backend_ctx->has_arm_register_allocation =
                    clGetDeviceInfo(device, 0x41EB, allocs.size() * sizeof(cl_uint), allocs.data(), NULL) == CL_SUCCESS &&
                    std::find(allocs.begin(), allocs.end(), 64u) != allocs.end();
            }
        }
    }

    backend_ctx->alignment       = dev_ctx->alignment;
    backend_ctx->global_mem_size = dev_ctx->global_mem_size;
    backend_ctx->max_alloc_size  = dev_ctx->max_alloc_size;
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, sizeof(size_t), &backend_ctx->image_max_buffer_size, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE2D_MAX_WIDTH, sizeof(size_t), &backend_ctx->image2d_max_width, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE2D_MAX_HEIGHT, sizeof(size_t), &backend_ctx->image2d_max_height, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE3D_MAX_WIDTH, sizeof(size_t), &backend_ctx->image3d_max_width, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE3D_MAX_HEIGHT, sizeof(size_t), &backend_ctx->image3d_max_height, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE3D_MAX_DEPTH, sizeof(size_t), &backend_ctx->image3d_max_depth, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(size_t), &backend_ctx->max_workgroup_size, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(cl_ulong), &backend_ctx->local_mem_size, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_SVM_CAPABILITIES, sizeof(cl_device_svm_capabilities), &backend_ctx->svm_caps, 0));

    if (opencl_c_version.major >= 3) {
        // Assume it is not available for 3.0, since it is optional in 3.0.
        // If compiling against 3.0, then we can query.
        backend_ctx->non_uniform_workgroups = false;
#if CL_TARGET_OPENCL_VERSION >= 300
        CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT, sizeof(cl_bool),
                                 &backend_ctx->non_uniform_workgroups, 0));
#endif
    } else {
        GGML_ASSERT(opencl_c_version.major == 2);
        // Non-uniform workgroup sizes is mandatory feature in v2.x.
        backend_ctx->non_uniform_workgroups = true;
    }

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // Adreno xmem F16xF32 GEMM, default on adreno, opt out with GGML_OPENCL_ADRENO_XMEM_GEMM=0.
    // This helps models with f16 attention weights, e.g., gpt-oss-20b-f16
    {
        const char * xmem_env = getenv("GGML_OPENCL_ADRENO_XMEM_GEMM");
        backend_ctx->adreno_xmem_gemm_enabled = backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
                                                (xmem_env ? atoi(xmem_env) != 0 : true);
    }
#endif

    // determine whether to use large buffer for Adreno
    backend_ctx->adreno_use_large_buffer = getenv("GGML_OPENCL_ADRENO_USE_LARGE_BUFFER") != nullptr &&
                                           backend_ctx->gpu_family == GPU_FAMILY::ADRENO;

    backend_ctx->kernel_compile_opts = ggml_opencl_make_compile_opts(backend_ctx.get());
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS,
                            sizeof(backend_ctx->fa.compute_units), &backend_ctx->fa.compute_units, NULL));

    // ragged moe, unspecified or non-zero means enabled, set to 0 to disable
    static const char * ragged_fp16_env = getenv("GGML_OPENCL_MOE_RAGGED_FP16");
    backend_ctx->adreno_use_moe_ragged = (ragged_fp16_env == NULL) ? 1 : (atoi(ragged_fp16_env) != 0);

    // ragged moe, tile-skip granularity (columns per skip-group): 8 = quarter (default),
    // 16 = half (legacy), 32 = disabled. Override with GGML_OPENCL_MOE_RAGGED_GRAN={8,16,32}
    static const char * ragged_gran_env = getenv("GGML_OPENCL_MOE_RAGGED_GRAN");
    backend_ctx->adreno_moe_ragged_skip_gran = (ragged_gran_env != NULL) ? atoi(ragged_gran_env) : 8;

    // whether fuse moe combine
    static const char * fuse_moe_bias_glu_env = getenv("GGML_OPENCL_FUSE_MOE_BIAS_GLU");
    backend_ctx->fuse_moe_bias_glu = fuse_moe_bias_glu_env == NULL ? 1 : (atoi(fuse_moe_bias_glu_env) != 0);

    static const char * fuse_moe_bias_combine_env = getenv("GGML_OPENCL_FUSE_MOE_BIAS_COMBINE");
    backend_ctx->fuse_moe_bias_combine = fuse_moe_bias_combine_env == NULL ? 1 : (atoi(fuse_moe_bias_combine_env) != 0);

    static const char * fuse_moe_combine_env = getenv("GGML_OPENCL_FUSE_MOE_COMBINE");
    backend_ctx->fuse_moe_combine = fuse_moe_combine_env == NULL ? 1 : (atoi(fuse_moe_combine_env) != 0);

    // ragged moe dp4 variant
    static const char * ragged_dp4_env = getenv("GGML_OPENCL_MOE_RAGGED");
    backend_ctx->adreno_use_moe_ragged_dp4 = ragged_dp4_env == NULL ? 1 : (atoi(ragged_dp4_env) != 0);

#ifdef GGML_OPENCL_USE_ADRENO_BIN_KERNELS
    // try loading adreno binary kernels if enabled
    // if fails to load, builtin kernels will be used
    {
        dl_handle * kernel_lib_handle = dl_load_library(KERNEL_LIB_NAME);
        backend_ctx->adreno_use_bin_kernels = false;

        if (kernel_lib_handle) {
            backend_ctx->get_adreno_bin_kernel_func = (get_adreno_bin_kernel_func_t)dl_get_sym(kernel_lib_handle, "get_adreno_kernels");
            if (backend_ctx->get_adreno_bin_kernel_func) {
                GGML_LOG_INFO("ggml_opencl: loaded bin kernel library %s\n", KERNEL_LIB_NAME);
                backend_ctx->adreno_use_bin_kernels = true;
            } else {
                GGML_LOG_INFO("ggml_opencl: bin kernel library %s is invalid, will use builtin kernels\n", KERNEL_LIB_NAME);
            }
        } else {
            GGML_LOG_INFO("ggml_opencl: failed to load %s, will use builtin kernels\n", KERNEL_LIB_NAME);
        }
    }
#endif // GGML_OPENCL_USE_ADRENO_BIN_KERNELS

    cl_int err;

    // A local ref of cl_context for convenience
    cl_context context = backend_ctx->context = dev_ctx->context;

    //CL_CHECK((queue = clCreateCommandQueue(context, device, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, &err),
    //    (err != CL_INVALID_QUEUE_PROPERTIES && err != CL_INVALID_VALUE ? err :
    //    (queue = clCreateCommandQueue(context, device, 0, &err), err)
    //)));
    cl_command_queue_properties command_queue_props = 0;
#ifdef GGML_OPENCL_PROFILING
    command_queue_props |= CL_QUEUE_PROFILING_ENABLE;
#endif
    backend_ctx->queue = nullptr;
#if CL_TARGET_OPENCL_VERSION >= 200
    // The queue's priority against the other GPU work of the device, such as the drawing of the app and of the system
    // (cl_khr_priority_hints): low by default, so that a phone stays responsive while a model runs; when nothing else uses
    // the GPU the work runs as fast (measured on Mali-G715: a 60 Hz drawing load missed frames next to generation at the
    // default priority and none at low, generation as fast). GGML_OPENCL_QUEUE_PRIORITY=default|low|medium|high:
    // default creates the queue without the hint, as upstream.
    {
        const char * env = getenv("GGML_OPENCL_QUEUE_PRIORITY");
        const std::string want = env ? env : "low";
        const cl_queue_properties prio = want == "low" ? CL_QUEUE_PRIORITY_LOW_KHR : want == "medium" ? CL_QUEUE_PRIORITY_MED_KHR :
                                         want == "high" ? CL_QUEUE_PRIORITY_HIGH_KHR : 0;
        if (prio == 0 && want != "default") {
            GGML_LOG_WARN("ggml_opencl: GGML_OPENCL_QUEUE_PRIORITY=%s is not default, low, medium or high, ignored\n", want.c_str());
        }
        if (prio != 0 && strstr(ext_buffer.data(), "cl_khr_priority_hints") != nullptr) {
            const cl_queue_properties props[] = { CL_QUEUE_PROPERTIES, command_queue_props, CL_QUEUE_PRIORITY_KHR, prio, 0 };
            backend_ctx->queue = clCreateCommandQueueWithProperties(context, device, props, &err);
            if (err != CL_SUCCESS) {
                GGML_LOG_WARN("ggml_opencl: a queue with priority %s failed (%d), the driver's default priority is used\n", want.c_str(), err);
                backend_ctx->queue = nullptr;
            } else {
                GGML_LOG_INFO("ggml_opencl: queue priority %s\n", want.c_str());
            }
        }
    }
#endif
    if (backend_ctx->queue == nullptr) {
        CL_CHECK((backend_ctx->queue = clCreateCommandQueue(context, device, command_queue_props, &err), err));
    }

    // delay kernel loading until the first buffer is created
    // load_cl_kernels(backend_ctx.get());

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // Allocate intermediate buffers and images
    size_t required_A_q_d_bytes = 311164928;
    size_t required_A_s_d_bytes = 38895616;
    size_t required_B_d_bytes = 45088768;

    // Ensure buffer sizes do not exceed the maximum allocation size
    size_t max_A_q_d_bytes = MIN(required_A_q_d_bytes, backend_ctx->max_alloc_size);
    size_t max_A_s_d_bytes = MIN(required_A_s_d_bytes, backend_ctx->max_alloc_size);
    size_t max_B_d_bytes   = MIN(required_B_d_bytes, backend_ctx->max_alloc_size);
    if (required_A_q_d_bytes > backend_ctx->max_alloc_size) {
        GGML_LOG_WARN("ggml_opencl: A_q_d buffer size reduced from %zu to %zu due to device limitations.\n",
                      required_A_q_d_bytes, max_A_q_d_bytes);
    }
    if (required_A_s_d_bytes > backend_ctx->max_alloc_size) {
        GGML_LOG_WARN("ggml_opencl: A_s_d buffer size reduced from %zu to %zu due to device limitations.\n",
                      required_A_s_d_bytes, max_A_s_d_bytes);
    }
    if (required_B_d_bytes > backend_ctx->max_alloc_size) {
        GGML_LOG_WARN("ggml_opencl: B_d buffer size reduced from %zu to %zu due to device limitations.\n",
                      required_B_d_bytes, max_B_d_bytes);
    }

    backend_ctx->prealloc_quant_trans.allocate(context, max_A_q_d_bytes);
    backend_ctx->prealloc_scales_trans.allocate(context, max_A_s_d_bytes);
    backend_ctx->prealloc_act_trans.allocate(context, max_B_d_bytes);
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

    backend_ctx->disable_fusion = getenv("GGML_OPENCL_DISABLE_FUSION") != nullptr;
    backend_ctx->disable_f16_matmul = getenv("GGML_OPENCL_DISABLE_F16_MATMUL") != nullptr;
    backend_ctx->disable_q8_ncol = getenv("GGML_OPENCL_DISABLE_INT8_BATCH") != nullptr;
    backend_ctx->disable_fa_img = getenv("GGML_OPENCL_DISABLE_FLASH_ATTN") != nullptr;
    if (const char * env = getenv("GGML_OPENCL_FA_TILE_MB")) {
        backend_ctx->fai_tile_bytes = (size_t)std::max(1, atoi(env)) << 20;
    }
    backend_ctx->host_buffer = dev_ctx->host_unified_memory && ggml_cl_vendor_params_for(backend_ctx->gpu_family).host_buffer &&
                               backend_ctx->image_support && getenv("GGML_OPENCL_DISABLE_HOST_BUFFER") == nullptr;
    std::fill(std::begin(backend_ctx->f16_matmul_type), std::end(backend_ctx->f16_matmul_type), true);
    if (const char * env = getenv("GGML_OPENCL_FUSE_MM_GLU")) {
        backend_ctx->fuse_mm_glu = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_RMS_ADD")) {
        backend_ctx->fuse_rms_add = atoi(env) != 0;
    }
    backend_ctx->disable_norm_rows       = getenv("GGML_OPENCL_DISABLE_NORM_ROWS") != nullptr;
    backend_ctx->disable_qkv_post_fusion = getenv("GGML_OPENCL_DISABLE_QKV_POST_FUSION") != nullptr;
    backend_ctx->disable_qk_norm_rope    = getenv("GGML_OPENCL_DISABLE_QK_NORM_ROPE") != nullptr;
    backend_ctx->disable_kv_write_fusion = getenv("GGML_OPENCL_DISABLE_KV_WRITE_FUSION") != nullptr;
    backend_ctx->disable_qkv_norm_rope   = getenv("GGML_OPENCL_DISABLE_QKV_NORM_ROPE") != nullptr;
    backend_ctx->disable_attn_strided    = getenv("GGML_OPENCL_DISABLE_ATTN_STRIDED") != nullptr;
    backend_ctx->disable_soft_max_f16    = getenv("GGML_OPENCL_DISABLE_SOFTMAX_F16") != nullptr;
    // fewer launches per generated token, on by default where measured (16-wide family); results differ at the rounding level
    if (const char * env = getenv("GGML_OPENCL_ATTN_SINGLE_TOKEN")) {
        backend_ctx->attn_single_token = atoi(env) != 0;
    } else {
        backend_ctx->attn_single_token = ggml_cl_sg16_family(backend_ctx->gpu_family);
    }
    if (const char * env = getenv("GGML_OPENCL_ATTN_DEBUG")) {
        backend_ctx->attn_debug = atoi(env);
    }
    if (const char * env = getenv("GGML_OPENCL_F16_MROW")) {
        backend_ctx->f16_mrow = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_F16_MROW_RPT")) {
        const int v = atoi(env);
        backend_ctx->f16_mrow_rpt = (v == 2 || v == 4 || v == 8 || v == 16) ? v : 1;
    }

    dev_ctx->backend_ctx = backend_ctx.release();
    return dev_ctx->backend_ctx;
}

static void ggml_cl_free(ggml_backend_t backend) {
    ggml_backend_opencl_context * ctx = (ggml_backend_opencl_context *) backend->context;
    ctx->free();
}

//------------------------------------------------------------------------------
// Backend API
//------------------------------------------------------------------------------

//
// backend
//
static const char * ggml_backend_opencl_name(ggml_backend_t backend) {
    return "OpenCL";

    UNUSED(backend);
}

static void ggml_backend_opencl_free(ggml_backend_t backend) {
    ggml_cl_free(backend);
}


// a tensor of a device buffer whose bytes are copied as they are (no layout conversion), on a GPU with async_input
static bool ggml_cl_async_plain(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
    const ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    const bool plain = tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_I32 ||
                       tensor->type == GGML_TYPE_I64 || tensor->type == GGML_TYPE_I16 || tensor->type == GGML_TYPE_I8;
    return ggml_cl_vendor_params_for(backend_ctx->gpu_family).async_input && plain && buf != nullptr &&
           buf->buft->iface.get_name == ggml_backend_opencl_buffer_type_get_name;
}

// Plain tensors in a device buffer are written without waiting: data must stay as it is until the backend is synchronized.
// Other tensors are converted while they are written (ggml_backend_opencl_buffer_set_tensor), which waits, as on GPUs
// without async_input.
static void ggml_backend_opencl_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * backend_ctx = static_cast<ggml_backend_opencl_context *>(backend->context);
    if (!ggml_cl_async_plain(backend_ctx, tensor)) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
        return;
    }
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    ggml_tensor_extra_cl * extra = (ggml_tensor_extra_cl *) tensor->extra;
    GGML_ASSERT(extra);
    // a view reuses its parent's extra, whose offset does not include view_offs
    CL_CHECK(clEnqueueWriteBuffer(backend_ctx->queue, extra->data_device, CL_FALSE, extra->offset + tensor->view_offs + offset, size, data,
                                  0, nullptr, nullptr));
}

// Plain tensors in a device buffer are read without waiting (the logits after a token): data holds them once the backend
// is synchronized. Others wait and read as ggml_backend_tensor_get_async does for a backend without this function.
static void ggml_backend_opencl_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * backend_ctx = static_cast<ggml_backend_opencl_context *>(backend->context);
    if (!ggml_cl_async_plain(backend_ctx, tensor)) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
        return;
    }
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    const ggml_tensor_extra_cl * extra = (const ggml_tensor_extra_cl *) tensor->extra;
    GGML_ASSERT(extra);
    sync_with_other_backends(backend_ctx);
    CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, extra->data_device, CL_FALSE, extra->offset + tensor->view_offs + offset, size, data,
                                 0, nullptr, nullptr));
}

static bool ggml_backend_opencl_cpy_tensor_async(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_UNUSED(backend);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
    return false;
}

static void ggml_backend_opencl_synchronize(ggml_backend_t backend) {
    auto * backend_ctx = static_cast<ggml_backend_opencl_context *>(backend->context);

    // the scheduler waits before every input it copies, mostly on a queue that has finished (several times per token)
    if (ggml_cl_vendor_params_for(backend_ctx->gpu_family).finish_sync) {
        CL_CHECK(clFinish(backend_ctx->queue));
        return;
    }
    cl_event evt;
    CL_CHECK(clEnqueueBarrierWithWaitList(backend_ctx->queue, 0, nullptr, &evt));
    CL_CHECK(clWaitForEvents(1, &evt));
    CL_CHECK(clReleaseEvent(evt));
}

// True if two tensors share OpenCL memory with overlapping byte ranges: the allocator may place a fused op's output over
// an input that is dead after it, which is safe for separate kernels but a race inside one fused kernel.
bool ggml_cl_tensors_overlap(const ggml_tensor * x, const ggml_tensor * y) {
    // tensors of CPU-side buffers outside the host allocations have no OpenCL memory (and the CPU's repacked weights an extra of the CPU)
    const bool hx = ggml_cl_host_alloc_of(x) != nullptr;
    const bool hy = ggml_cl_host_alloc_of(y) != nullptr;
    if ((!hx && (!x->extra || ggml_cl_in_cpu_repack(x))) || (!hy && (!y->extra || ggml_cl_in_cpu_repack(y)))) { return false; }
    cl_mem mx, my;
    cl_ulong xo, yo;
    ggml_cl_tensor_mem(x, &mx, &xo);
    ggml_cl_tensor_mem(y, &my, &yo);
    if (mx != my) { return false; }
    const cl_ulong xe = xo + ggml_nbytes(x);
    const cl_ulong ye = yo + ggml_nbytes(y);
    return xo < ye && yo < xe;
}

// Detect the MoE combine epilogue: router-weight MUL ([n_embd,k,nt] * [1,k,nt]) followed
// by k VIEWs of it and a (k-1)-long ADD reduction chain producing [n_embd, nt]. When it
// matches (and the output does not alias the inputs), the whole subgraph collapses to one
// weighted-sum-across-experts kernel.
static bool ggml_opencl_can_fuse_moe_combine(const struct ggml_cgraph * cgraph, int node_idx,
                                             const ggml_tensor ** out_final_add) {
    const ggml_tensor * mul = cgraph->nodes[node_idx];
    if (mul->op != GGML_OP_MUL) { return false; }
    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    if (!experts || !weights) { return false; }
    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) { return false; }

    const int64_t n_embd = experts->ne[0];
    const int64_t k      = experts->ne[1];
    const int64_t nt     = experts->ne[2];
    if (k < 2 || k > 64 || experts->ne[3] != 1 || n_embd % 4 != 0) { return false; }
    if (weights->ne[0] != 1 || weights->ne[1] != k || weights->ne[2] != nt || weights->ne[3] != 1) { return false; }
    if (mul->ne[0] != n_embd || mul->ne[1] != k || mul->ne[2] != nt) { return false; }
    // the fused kernel needs contiguous experts/weights and a contiguous 2D dst
    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights)) { return false; }

    const int n_nodes = 1 + (int)k + (int)(k - 1);  // MUL + k*VIEW + (k-1)*ADD
    if (n_nodes >= 32) { return false; }
    if (node_idx + n_nodes > cgraph->n_nodes) { return false; }

    enum ggml_op ops[1 + 64 + 63];
    int n = 0;
    ops[n++] = GGML_OP_MUL;
    for (int j = 0; j < (int)k;     ++j) { ops[n++] = GGML_OP_VIEW; }
    for (int j = 0; j < (int)k - 1; ++j) { ops[n++] = GGML_OP_ADD;  }
    const int outs[] = { node_idx + n_nodes - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, n_nodes, ops, outs, 1)) { return false; }

    for (int j = 0; j < (int)k; ++j) {
        const ggml_tensor * vw = cgraph->nodes[node_idx + 1 + j];
        if (vw->op != GGML_OP_VIEW || vw->src[0] != mul || vw->ne[0] != n_embd || vw->ne[1] != nt) { return false; }
    }
    const ggml_tensor * final_add = cgraph->nodes[node_idx + n_nodes - 1];
    if (final_add->op != GGML_OP_ADD || final_add->type != GGML_TYPE_F32 ||
        final_add->ne[0] != n_embd || final_add->ne[1] != nt || final_add->ne[2] != 1) { return false; }
    if (!ggml_is_contiguous(final_add)) { return false; }
    // the fused kernel reads experts + writes final_add in one pass; bail if the
    // pool allocator overlapped the output with the (large) experts input -- would race.
    // The small weights input is copied to a private scratch in the dispatch, so its own
    // aliasing with the output is handled there and does not block the fusion.
    if (ggml_cl_tensors_overlap(experts, final_add)) { return false; }

    *out_final_add = final_add;
    return true;
}

// Detect the gpt-oss MoE bias+activation epilogue on the PREFILL path:
// {MUL_MAT_ID(gate), ADD_ID(gate_bias), MUL_MAT_ID(up), ADD_ID(up_bias), GLU(swiglu_oai)}.
// The two matmuls still run as their own dispatches (the prefill GEMM is the vendor's);
// what collapses is the epilogue - both add_id passes are in-place read-modify-writes of a
// tensor the GLU immediately reads again, so they are three full passes over the same
// [n_ff, n_expert_used, n_tokens] f32 tensor where one suffices.
//
// The decode counterpart is handled by the mxfp4 fused GEMV arm in ggml_opencl_can_fuse,
// which folds the matmul too; this one deliberately fires only when that cannot (ne[2] > 1).
static bool ggml_opencl_can_fuse_moe_bias_glu(const struct ggml_cgraph * cgraph, int node_idx) {
    if (node_idx + 4 >= cgraph->n_nodes) {
        return false;
    }

    const enum ggml_op mg_ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };
    const int          mg_out[] = { node_idx + 4 };
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, 5, mg_ops, mg_out, 1)) {
        return false;
    }

    const ggml_tensor * gmm = cgraph->nodes[node_idx];
    const ggml_tensor * gad = cgraph->nodes[node_idx+1];
    const ggml_tensor * umm = cgraph->nodes[node_idx+2];
    const ggml_tensor * uad = cgraph->nodes[node_idx+3];
    const ggml_tensor * glu = cgraph->nodes[node_idx+4];

    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU_OAI) {
        return false;
    }
    // Prefill only - at one token the mxfp4 arm above folds the matmul as well.
    if (gmm->src[1]->ne[2] == 1) {
        return false;
    }
    // Wiring: both matmuls share the activation and the expert selection, each add_id
    // biases its own matmul, and the GLU consumes the two biased results as separate
    // operands (so the same-buffer ne00_off/ne10_off split path is not in play).
    if (gad->src[0] != gmm || uad->src[0] != umm ||
        glu->src[0] != gad || glu->src[1] != uad ||
        umm->src[1] != gmm->src[1] || umm->src[2] != gmm->src[2]) {
        return false;
    }
    // A swapped GLU would exchange the gate/up roles the fused kernel hard-codes.
    if (ggml_get_op_params_i32(glu, 1)) {
        return false;
    }
    if (gad->type != GGML_TYPE_F32 || uad->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (!gad->src[1] || gad->src[1]->type != GGML_TYPE_F32 ||
        !uad->src[1] || uad->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (!gad->src[2] || gad->src[2]->type != GGML_TYPE_I32 || uad->src[2] != gad->src[2]) {
        return false;
    }
    // Full width on both operands: the kernel writes one output element per input pair.
    if (!ggml_are_same_shape(gad, uad) || glu->ne[0] != gad->ne[0] ||
        glu->ne[1] != gad->ne[1] || glu->ne[2] != gad->ne[2] || glu->ne[3] != gad->ne[3]) {
        return false;
    }
    if (gad->ne[3] != 1) {
        return false;
    }
    // The destination is addressed by (expert slot, token) rather than the GLU's flat row
    // walk; those agree only for a contiguous destination.
    if (!ggml_is_contiguous(glu) || !ggml_is_contiguous(gmm) || !ggml_is_contiguous(umm)) {
        return false;
    }
    return true;
}

static bool ggml_opencl_can_fuse_moe_bias_combine(const struct ggml_cgraph * cgraph, int node_idx,
                                                  const ggml_tensor ** out_final_add) {
    if (node_idx + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * add = cgraph->nodes[node_idx];
    if (add->op != GGML_OP_ADD_ID) {
        return false;
    }
    const ggml_tensor * mul = cgraph->nodes[node_idx+1];
    if (mul->op != GGML_OP_MUL || mul->src[0] != add) {
        return false;
    }

    const ggml_tensor * final_add = NULL;
    if (!ggml_opencl_can_fuse_moe_combine(cgraph, node_idx+1, &final_add)) {
        return false;
    }

    const ggml_tensor * raw  = add->src[0];
    const ggml_tensor * bias = add->src[1];
    const ggml_tensor * ids  = add->src[2];
    if (!raw || !bias || !ids) {
        return false;
    }
    if (raw->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || add->type != GGML_TYPE_F32) {
        return false;
    }
    // The combine reads the raw matmul output with the strides it computed from the
    // add_id result, so the two must have the same layout.
    if (!ggml_are_same_shape(raw, add) || !ggml_is_contiguous(raw)) {
        return false;
    }
    if (raw->nb[1] != add->nb[1] || raw->nb[2] != add->nb[2]) {
        return false;
    }
    // ids is indexed as [expert slot, token]; the combine walks the same two axes.
    if (ids->ne[0] < add->ne[1] || ids->ne[1] < add->ne[2]) {
        return false;
    }

    // Whole-run escape check: ADD_ID + MUL + k VIEWs + (k-1) ADDs, only the last node escapes.
    const int k       = (int)add->ne[1];
    const int n_nodes = 2 + k + (k - 1);
    if (n_nodes >= 32 || node_idx + n_nodes > cgraph->n_nodes) {
        return false;
    }
    enum ggml_op ops[32];
    int n = 0;
    ops[n++] = GGML_OP_ADD_ID;
    ops[n++] = GGML_OP_MUL;
    for (int j = 0; j < k;     ++j) ops[n++] = GGML_OP_VIEW;
    for (int j = 0; j < k - 1; ++j) ops[n++] = GGML_OP_ADD;
    const int outs[] = { node_idx + n_nodes - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, n_nodes, ops, outs, 1)) {
        return false;
    }

    *out_final_add = final_add;
    return true;
}

static bool ggml_opencl_can_fuse(const ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops) {

    // glu(mul_mat(Wg,x), mul_mat(Wu,x)) - the FFN gate/up GEMVs + GLU. This is a
    // non-linear subgraph (up does NOT consume gate), so the contiguous
    // ggml_can_fuse below rejects it; use ggml_can_fuse_subgraph with the glu as
    // the sole output and validate the edges explicitly. q4_K decode only;
    // byte-identical to the per-op path.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_MUL_MAT &&
        ops.begin()[1] == GGML_OP_MUL_MAT && ops.begin()[2] == GGML_OP_GLU) {
        const enum ggml_op glu_ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
        const int          glu_out[] = { node_idx + 2 };
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, 3, glu_ops, glu_out, 1)) {
            return false;
        }

        const ggml_tensor *gate = cgraph->nodes[node_idx];
        const ggml_tensor *up   = cgraph->nodes[node_idx+1];
        const ggml_tensor *glu  = cgraph->nodes[node_idx+2];

        if (ggml_get_src_scale(gate, 0) || ggml_get_src_scale(up, 0)) {
            return false;
        }

        // decode GEMV path only (single token); prefill GEMM is separate
        if (gate->ne[1] != 1 || up->ne[1] != 1) {
            return false;
        }
        // both projections must be q4_K weights, f32 activation/output
        if (gate->src[0]->type != GGML_TYPE_Q4_K || up->src[0]->type != GGML_TYPE_Q4_K ||
            gate->src[1]->type != GGML_TYPE_F32  || up->src[1]->type != GGML_TYPE_F32  ||
            gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
            return false;
        }
        // gate and up must share the same activation and have matching shape/stride
        if (gate->src[1] != up->src[1] ||
            !ggml_are_same_shape(gate->src[0], up->src[0]) ||
            !ggml_are_same_stride(gate->src[0], up->src[0])) {
            return false;
        }
        // GLU must read gate as src[0] and up as src[1], no swap (the fused
        // epilogue applies the activation to gate, multiplies by up)
        if (glu->src[0] != gate || glu->src[1] != up) {
            return false;
        }
        if (ggml_get_op_params_i32(glu, 1) /* swapped */) {
            return false;
        }
        // SWIGLU_OAI carries extra alpha/limit params -> not handled by the fused kernel
        if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI) {
            return false;
        }
        // the fused kernel reads the standard noshuffle image layout; the tiled
        // layout packs weights differently -> defer those to the per-op path
        if (use_q4k_tiled(backend_ctx, gate->src[0]) || use_q4k_tiled(backend_ctx, up->src[0])) {
            return false;
        }
        // q4_K bin kernel requires 32b transposed layout, not compatible with the fused gemv
        if (use_q4_k_bin_kernels(backend_ctx, gate->src[0]) || use_q4_k_bin_kernels(backend_ctx, up->src[0])) {
            return false;
        }
        // that noshuffle layout is only produced at set_tensor time when
        // use_adreno_kernels() accepts the weight (ne0 >= 512 && ne1 >= 512).
        // Smaller weights stay in the plain q4_K layout, which this kernel would
        // misread -> defer them to the per-op path. Real FFN gate/up weights are
        // far above the threshold, so production dispatch is unchanged.
        if (!use_adreno_kernels(backend_ctx, gate->src[0]) ||
            !use_adreno_kernels(backend_ctx, up->src[0])) {
            return false;
        }
        // In the unfused graph only the gate/up GEMVs read the activation, so the
        // allocator may place the GLU output over it. The fused kernel reads the
        // activation while it writes that output, so workgroups that finish early
        // overwrite input that others still read -> keep the per-op path then.
        if (ggml_cl_tensors_overlap(gate->src[1], glu)) {
            return false;
        }
        return true;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        // rms_norm only supports f32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        // if rms_norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] &&
            !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        // rms_norm assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }
    } else if (ops.size() == 3 && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL && ops.begin()[2] == GGML_OP_ADD) {
        const ggml_tensor *norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul  = cgraph->nodes[node_idx+1];
        const ggml_tensor *add  = cgraph->nodes[node_idx+2];
        const ggml_tensor *w    = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        const ggml_tensor *b    = add->src[0] == mul  ? add->src[1] : add->src[0];

        // norm fusion only supports F32
        if (norm->src[0]->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
            return false;
        }

        if (norm->src[0]->ne[0] % 4 != 0) {
            return false;
        }

        if (!ggml_is_contiguous(norm->src[0]) || !ggml_is_contiguous(w) || !ggml_is_contiguous(b)) {
            return false;
        }
    } else if (ops.size() == 3 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL && ops.begin()[2] == GGML_OP_ADD) {
        // rms_norm(x) * w + b, fused (residual). Mirrors the RMS_NORM+MUL gate
        // plus the residual-add operand's constraints.
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = cgraph->nodes[node_idx+2];
        const ggml_tensor *w        = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        const ggml_tensor *b        = add->src[0] == mul      ? add->src[1] : add->src[0];

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        if (w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
            return false;
        }
        if (rms_norm->src[0]->ne[0] % 4 != 0) {
            return false;
        }
        // if rms_norm is the B operand of mul, broadcast is not handled
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }
        // the residual must match the normed output shape (no add broadcast)
        if (!ggml_are_same_shape(b, add)) {
            return false;
        }
        // rms_norm assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1]) ||
            !ggml_is_contiguous_rows(b)) {
            return false;
        }
    } else if (ops.size() == 3 && ops.begin()[0] == GGML_OP_GROUP_NORM && ops.begin()[1] == GGML_OP_MUL && ops.begin()[2] == GGML_OP_ADD) {
        const ggml_tensor *gn = cgraph->nodes[node_idx];
        const ggml_tensor *mul = cgraph->nodes[node_idx+1];
        const ggml_tensor *add = cgraph->nodes[node_idx+2];
        const ggml_tensor *w   = mul->src[0] == gn ? mul->src[1] : mul->src[0];
        const ggml_tensor *b   = add->src[0] == mul ? add->src[1] : add->src[0];

        if (gn->src[0]->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
            return false;
        }

        if (!ggml_is_contiguous(gn->src[0]) || !ggml_is_contiguous(w) || !ggml_is_contiguous(b)) {
            return false;
        }
    }

    return true;
}

// Single-token q4_0 GEMV that kernel_mul_mat_q4_0_f32_8x_flat_multi can run.
static bool ggml_cl_is_q4_0_gemv(const ggml_tensor * t) {
    return t->op == GGML_OP_MUL_MAT && (t->flags & GGML_TENSOR_FLAG_COMPUTE) &&
        t->src[0]->type == GGML_TYPE_Q4_0 && t->src[1]->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32 &&
        t->src[1]->ne[1] == 1 && t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1 &&
        t->src[0]->ne[2] == 1 && t->src[0]->ne[3] == 1 && t->src[0]->view_src == nullptr &&
        t->src[0]->buffer != nullptr && t->src[0]->buffer->buft->iface.get_name == ggml_backend_opencl_buffer_type_get_name &&
        ggml_get_src_scale(t, 0) == nullptr &&
        ggml_is_contiguous(t->src[0]) && ggml_is_contiguous(t->src[1]) && ggml_is_contiguous(t);
}

// Single-token q4_K GEMV that kernel_mul_mv_q4_K_f32_flat_multi can run (16-wide family, weights in the flat layout).
static bool ggml_cl_is_q4_K_gemv(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    return backend_ctx->kernel_mul_mv_q4_K_f32_flat_multi != nullptr &&
        t->op == GGML_OP_MUL_MAT && (t->flags & GGML_TENSOR_FLAG_COMPUTE) &&
        t->src[0]->type == GGML_TYPE_Q4_K && t->src[1]->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32 &&
        t->src[1]->ne[1] == 1 && t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1 &&
        t->src[0]->ne[2] == 1 && t->src[0]->ne[3] == 1 && t->src[0]->view_src == nullptr &&
        t->src[0]->buffer != nullptr && t->src[0]->buffer->buft->iface.get_name == ggml_backend_opencl_buffer_type_get_name &&
        !ggml_cl_cpu_layout(t->src[0]) && ggml_get_src_scale(t, 0) == nullptr &&
        ggml_is_contiguous(t->src[0]) && ggml_is_contiguous(t->src[1]) && ggml_is_contiguous(t);
}

// Node i together with up to two later q4_K GEMVs on the same src1 (Q/K/V), the gate and up GEMVs with the SwiGLU after
// them, or one GEMV with the residual ADD after it, in one launch (kernel_mul_mv_q4_K_f32_flat_multi / _swiglu: each row as
// the plain flat kernel computes it). A later GEMV is pulled forward only if no node in between reads or writes its output
// or writes src1. A single GEMV without a fused ADD runs the plain kernel.
static bool ggml_cl_q4_K_gemv_multi(ggml_backend_t backend, ggml_cgraph * cgraph, int i, std::vector<bool> & done) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    const ggml_tensor * node = cgraph->nodes[i];
    const ggml_tensor * src1 = node->src[1];

    ggml_tensor * mats[3] = { cgraph->nodes[i], nullptr, nullptr };
    int n = 1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 32 && n < 3; j++) {
        ggml_tensor * cand = cgraph->nodes[j];
        if (done[j] || !ggml_cl_is_q4_K_gemv(backend_ctx, cand) || cand->src[1] != src1 || cand->src[0]->ne[0] != node->src[0]->ne[0]) {
            continue;
        }
        bool conflict = false;
        for (int k = i + 1; k < j && !conflict; k++) {
            const ggml_tensor * t = cgraph->nodes[k];
            if (done[k]) {
                continue;
            }
            conflict = ggml_cl_tensors_overlap(t, cand) || ggml_cl_tensors_overlap(t, src1);
            for (int s = 0; s < GGML_MAX_SRC && t->src[s] && !conflict; s++) {
                conflict = ggml_cl_tensors_overlap(t->src[s], cand);
            }
        }
        if (conflict) {
            break;
        }
        mats[n++] = cand;
    }

    const int     rows = 2; // N_DST of mul_mv_q4_k_f32_flat.cl with SG16_GPU
    const size_t  nth  = 16;
    const int     ne00 = node->src[0]->ne[0];
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;

    // the FFN gate and up GEMVs (nodes i and i + 1) whose only reader is the SwiGLU at i + 2: one launch writes silu(gate)*up
    if (n == 2 && mats[1] == cgraph->nodes[i + 1] && i + 2 < cgraph->n_nodes && backend_ctx->kernel_mul_mv_q4_K_f32_flat_swiglu != nullptr) {
        ggml_tensor * glu = cgraph->nodes[i + 2];
        const enum ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
        const int outputs[] = { i + 2 };
        if (glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && ggml_get_op_params_i32(glu, 1) == 0 &&
            glu->src[1] != nullptr && ((glu->src[0] == mats[0] && glu->src[1] == mats[1]) || (glu->src[0] == mats[1] && glu->src[1] == mats[0])) &&
            !done[i + 2] && ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1) && glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) &&
            ggml_are_same_shape(glu, mats[0]) && ggml_are_same_shape(mats[0], mats[1]) && !ggml_cl_tensors_overlap(glu, src1) &&
            (glu->extra != nullptr || ggml_cl_host_alloc_of(glu) != nullptr)) {
            const ggml_tensor * gate = glu->src[0];
            const ggml_tensor * up   = glu->src[1];
            ggml_tensor_extra_cl_q4_K * eg = (ggml_tensor_extra_cl_q4_K *)gate->src[0]->extra;
            ggml_tensor_extra_cl_q4_K * eu = (ggml_tensor_extra_cl_q4_K *)up->src[0]->extra;
            cl_mem   memd;
            cl_ulong offsetd;
            ggml_cl_tensor_mem(glu, &memd, &offsetd);
            const int ne01 = gate->src[0]->ne[1];
            cl_kernel k = backend_ctx->kernel_mul_mv_q4_K_f32_flat_swiglu;
            CL_CHECK(clSetKernelArg(k,  0, sizeof(cl_mem),   &eg->q));
            CL_CHECK(clSetKernelArg(k,  1, sizeof(cl_mem),   &eg->s));
            CL_CHECK(clSetKernelArg(k,  2, sizeof(cl_mem),   &eg->d));
            CL_CHECK(clSetKernelArg(k,  3, sizeof(cl_mem),   &eg->dm));
            CL_CHECK(clSetKernelArg(k,  4, sizeof(cl_mem),   &eu->q));
            CL_CHECK(clSetKernelArg(k,  5, sizeof(cl_mem),   &eu->s));
            CL_CHECK(clSetKernelArg(k,  6, sizeof(cl_mem),   &eu->d));
            CL_CHECK(clSetKernelArg(k,  7, sizeof(cl_mem),   &eu->dm));
            CL_CHECK(clSetKernelArg(k,  8, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(k,  9, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(k, 10, sizeof(cl_mem),   &memd));
            CL_CHECK(clSetKernelArg(k, 11, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(k, 12, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(k, 13, sizeof(int),      &ne01));
            const int rows_sw = 1; // N_DST_SW of the swiglu kernel
            size_t global_work_size[] = { (size_t)CEIL_DIV(ne01, rows_sw)*nth, 1, 1 };
            size_t local_work_size[]  = { nth, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(k, 3, global_work_size, local_work_size, glu);
            done[i] = done[i + 1] = done[i + 2] = true;
            return true;
        }
    }
    // a single GEMV whose only reader is the next node, an ADD of a vector of the same shape (the residual after the attention
    // output and the FFN down projections): the kernel adds it as it writes the rows. The ADD's output must not overlap src1,
    // which other work-groups still read.
    ggml_tensor * add = nullptr;
    const ggml_tensor * res = nullptr;
    if (n == 1 && i + 1 < cgraph->n_nodes && !done[i + 1] && ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD })) {
        ggml_tensor * a = cgraph->nodes[i + 1];
        const ggml_tensor * r = a->src[0] == node ? a->src[1] : a->src[0];
        if (r != node && r->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && ggml_are_same_shape(r, node) &&
            ggml_is_contiguous(r) && ggml_is_contiguous(a) && (r->extra != nullptr || ggml_cl_host_alloc_of(r) != nullptr) &&
            (a->extra != nullptr || ggml_cl_host_alloc_of(a) != nullptr) && !ggml_cl_tensors_overlap(a, src1)) {
            add = a;
            res = r;
        }
    }
    if (n < 2 && add == nullptr) {
        return false;
    }

    int groups[3] = { 0, 0, 0 };
    for (int m = 0; m < n; m++) {
        groups[m] = CEIL_DIV(mats[m]->src[0]->ne[1], rows);
    }
    const int g1 = groups[0];
    const int g2 = groups[0] + groups[1];
    cl_kernel kernel = backend_ctx->kernel_mul_mv_q4_K_f32_flat_multi;
    for (int m = 0; m < 3; m++) {
        ggml_tensor * t = mats[m] ? mats[m] : mats[0];
        ggml_tensor_extra_cl_q4_K * extra0 = (ggml_tensor_extra_cl_q4_K *)t->src[0]->extra;
        cl_mem   memd;
        cl_ulong offsetd;
        ggml_cl_tensor_mem(m == 0 && add ? add : t, &memd, &offsetd);
        const int ne01 = t->src[0]->ne[1];
        CL_CHECK(clSetKernelArg(kernel, m*7 + 0, sizeof(cl_mem),   &extra0->q));
        CL_CHECK(clSetKernelArg(kernel, m*7 + 1, sizeof(cl_mem),   &extra0->s));
        CL_CHECK(clSetKernelArg(kernel, m*7 + 2, sizeof(cl_mem),   &extra0->d));
        CL_CHECK(clSetKernelArg(kernel, m*7 + 3, sizeof(cl_mem),   &extra0->dm));
        CL_CHECK(clSetKernelArg(kernel, m*7 + 4, sizeof(cl_mem),   &memd));
        CL_CHECK(clSetKernelArg(kernel, m*7 + 5, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, m*7 + 6, sizeof(int),      &ne01));
    }
    cl_mem   memr = extra1->data_device;
    cl_ulong offr = 0;
    if (res) {
        ggml_cl_tensor_mem(res, &memr, &offr);
    }
    const int has_res = res != nullptr;
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 24, sizeof(int),      &g1));
    CL_CHECK(clSetKernelArg(kernel, 25, sizeof(int),      &g2));
    CL_CHECK(clSetKernelArg(kernel, 26, sizeof(cl_mem),   &memr));
    CL_CHECK(clSetKernelArg(kernel, 27, sizeof(cl_ulong), &offr));
    CL_CHECK(clSetKernelArg(kernel, 28, sizeof(int),      &has_res));

    size_t global_work_size[] = { (size_t)(groups[0] + groups[1] + groups[2])*nth, 1, 1 };
    size_t local_work_size[]  = { nth, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, add ? add : mats[0]);

    for (int m = 0; m < n; m++) {
        done[std::find(cgraph->nodes, cgraph->nodes + cgraph->n_nodes, mats[m]) - cgraph->nodes] = true;
    }
    if (add) {
        done[i + 1] = true;
    }
    return true;
}

// Run node i together with up to two later q4_0 GEMVs on the same src1 (the Q/K/V or gate/up projections).
// A later GEMV is pulled forward only if no node in between reads or writes its output or writes src1.
static bool ggml_cl_q4_0_gemv_multi(ggml_backend_t backend, ggml_cgraph * cgraph, int i, std::vector<bool> & done) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    const ggml_tensor * node = cgraph->nodes[i];
    const ggml_tensor * src1 = node->src[1];

    ggml_tensor * mats[3] = { cgraph->nodes[i], nullptr, nullptr };
    int n = 1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 32 && n < 3; j++) {
        ggml_tensor * cand = cgraph->nodes[j];
        if (done[j] || !ggml_cl_is_q4_0_gemv(cand) || cand->src[1] != src1 || cand->src[0]->ne[0] != node->src[0]->ne[0]) {
            continue;
        }
        bool conflict = false;
        for (int k = i + 1; k < j && !conflict; k++) {
            const ggml_tensor * t = cgraph->nodes[k];
            if (done[k]) {
                continue;
            }
            conflict = ggml_cl_tensors_overlap(t, cand) || ggml_cl_tensors_overlap(t, src1);
            for (int s = 0; s < GGML_MAX_SRC && t->src[s] && !conflict; s++) {
                conflict = ggml_cl_tensors_overlap(t->src[s], cand);
            }
        }
        if (conflict) {
            break;
        }
        mats[n++] = cand;
    }
    // the 16-wide family also runs a single GEMV here
    cl_kernel kernel = backend_ctx->kernel_mul_mat_q4_0_f32_sg16_multi;
    if (n < 2 && kernel == nullptr) {
        return false;
    }

    // N_DST = 8 rows per subgroup and work-group (16-wide, 64-wide on Adreno), as in the single-matrix dispatch; the 16-wide
    // family's kernel: q4_0_gemv_rows rows per 64-wide work-group
    const size_t nth  = kernel != nullptr ? 64 : backend_ctx->gpu_family == ADRENO ? 64 : 16;
    const int    rows = kernel != nullptr ? backend_ctx->q4_0_gemv_rows : 8;
    if (kernel == nullptr) {
        kernel = backend_ctx->kernel_mul_mat_q4_0_f32_8x_flat_multi;
    }
    // the FFN gate and up GEMVs (nodes i and i + 1) whose only reader is the SwiGLU at i + 2: one launch writes silu(gate)*up
    if (n == 2 && mats[1] == cgraph->nodes[i + 1] && i + 2 < cgraph->n_nodes && backend_ctx->kernel_mul_mat_q4_0_f32_sg16_swiglu != nullptr &&
        kernel == backend_ctx->kernel_mul_mat_q4_0_f32_sg16_multi && !backend_ctx->disable_fusion) {
        ggml_tensor * glu = cgraph->nodes[i + 2];
        const enum ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
        const int outputs[] = { i + 2 };
        if (glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && ggml_get_op_params_i32(glu, 1) == 0 &&
            glu->src[1] != nullptr && ((glu->src[0] == mats[0] && glu->src[1] == mats[1]) || (glu->src[0] == mats[1] && glu->src[1] == mats[0])) &&
            !done[i + 2] && ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1) && glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) &&
            ggml_are_same_shape(glu, mats[0]) && ggml_are_same_shape(mats[0], mats[1]) && !ggml_cl_tensors_overlap(glu, src1) &&
            (glu->extra != nullptr || ggml_cl_host_alloc_of(glu) != nullptr)) {
            const ggml_tensor * gate = glu->src[0];
            const ggml_tensor * up   = glu->src[1];
            ggml_tensor_extra_cl_q4_0 * eg = (ggml_tensor_extra_cl_q4_0 *)gate->src[0]->extra;
            ggml_tensor_extra_cl_q4_0 * eu = (ggml_tensor_extra_cl_q4_0 *)up->src[0]->extra;
            ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
            const cl_ulong offset1 = extra1->offset + src1->view_offs;
            cl_mem   memd;
            cl_ulong offsetd;
            ggml_cl_tensor_mem(glu, &memd, &offsetd);
            const int ne00 = gate->src[0]->ne[0];
            const int ne01 = gate->src[0]->ne[1];
            cl_kernel k = backend_ctx->kernel_mul_mat_q4_0_f32_sg16_swiglu;
            CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem),   &eg->q));
            CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_mem),   &eg->d));
            CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_mem),   &eu->q));
            CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_mem),   &eu->d));
            CL_CHECK(clSetKernelArg(k, 4, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(k, 5, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(k, 6, sizeof(cl_mem),   &memd));
            CL_CHECK(clSetKernelArg(k, 7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(k, 8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(k, 9, sizeof(int),      &ne01));
            size_t global_work_size[] = { (size_t)CEIL_DIV(ne01, backend_ctx->q4_0_gemv_rows)*64, 1, 1 };
            size_t local_work_size[]  = { 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(k, 3, global_work_size, local_work_size, glu);
            done[i] = done[i + 1] = done[i + 2] = true;
            return true;
        }
    }
    // a single GEMV whose only reader is the next node, an ADD of a vector of the same shape (the residual after the attention
    // output and the FFN down projections): the 16-wide kernel adds it as it writes the rows. The ADD's output must not overlap
    // src1, which other work-groups still read.
    ggml_tensor * add = nullptr;
    const ggml_tensor * res = nullptr;
    if (n == 1 && kernel == backend_ctx->kernel_mul_mat_q4_0_f32_sg16_multi && !backend_ctx->disable_fusion &&
        i + 1 < cgraph->n_nodes && !done[i + 1] && ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD })) {
        ggml_tensor * a = cgraph->nodes[i + 1];
        const ggml_tensor * r = a->src[0] == node ? a->src[1] : a->src[0];
        if (r != node && r->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && ggml_are_same_shape(r, node) &&
            ggml_is_contiguous(r) && ggml_is_contiguous(a) && (r->extra != nullptr || ggml_cl_host_alloc_of(r) != nullptr) &&
            (a->extra != nullptr || ggml_cl_host_alloc_of(a) != nullptr) && !ggml_cl_tensors_overlap(a, src1)) {
            add = a;
            res = r;
        }
    }
    // that GEMV + ADD followed by the RMS_NORM of the sum and a MUL by a weight row (the input norm of the next block): the
    // last work-group of the launch computes the norm with the sums of kernel_rms_norm_mul and writes the MUL's output.
    // Every work-group has read src1 and the residual before it counts itself, so the MUL's output may take their memory
    // (the allocator gives it the GEMV input's, which is free after the GEMV).
    if (add != nullptr && backend_ctx->kernel_mul_mat_q4_0_f32_sg16_add_norm != nullptr && !backend_ctx->disable_gemv_norm &&
        i + 3 < cgraph->n_nodes && !done[i + 2] && !done[i + 3]) {
        const enum ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int outputs[] = { i + 1, i + 3 };
        ggml_tensor * rms = cgraph->nodes[i + 2];
        ggml_tensor * mul = cgraph->nodes[i + 3];
        const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
        const int nr = (int)add->ne[0];
        // the work-group size of ggml_opencl_op_rms_norm_fused
        const int sgs    = ggml_cl_sg16_family(backend_ctx->gpu_family) ? 16 : 0;
        const int max_wg = (int)backend_ctx->get_kernel_workgroup_size(backend_ctx->rms_norm.kernel_rms_norm_mul);
        int norm_nth = sgs;
        while (norm_nth < nr && norm_nth < max_wg) {
            norm_nth *= 2;
        }
        norm_nth = MIN(MIN(norm_nth, max_wg), MIN(nr, sgs*sgs));
        cl_mem memx = nullptr, memw = nullptr, memy = nullptr;
        cl_ulong offx = 0, offw = 0, offy = 0;
        bool ok = sgs == 16 && rms->op == GGML_OP_RMS_NORM && rms->src[0] == add && mul->op == GGML_OP_MUL && w != nullptr && w != rms &&
                  ggml_can_fuse_subgraph(cgraph, i, 4, ops, outputs, 2) && ggml_nrows(add) == 1 && nr % 4 == 0 &&
                  norm_nth % 64 == 0 && norm_nth <= 256 && rms->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                  w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_nelements(w) == nr && w->ne[0] == nr &&
                  ggml_is_contiguous(mul) && ggml_are_same_shape(mul, add) &&
                  (w->extra != nullptr || ggml_cl_host_alloc_of(w) != nullptr) &&
                  (mul->extra != nullptr || ggml_cl_host_alloc_of(mul) != nullptr) &&
                  !ggml_cl_tensors_overlap(mul, add) && !ggml_cl_tensors_overlap(mul, w);
        if (ok) {
            ggml_cl_tensor_mem(add, &memx, &offx);
            ggml_cl_tensor_mem(w,   &memw, &offw);
            ggml_cl_tensor_mem(mul, &memy, &offy);
            ok = offx % 16 == 0 && offw % 16 == 0 && offy % 16 == 0;
        }
        if (ok) {
            float eps;
            memcpy(&eps, rms->op_params, sizeof(float));
            ggml_tensor_extra_cl_q4_0 * extra0 = (ggml_tensor_extra_cl_q4_0 *)node->src[0]->extra;
            ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
            const cl_ulong offset1 = extra1->offset + src1->view_offs;
            cl_mem   memr;
            cl_ulong offr;
            ggml_cl_tensor_mem(res, &memr, &offr);
            const int ne00 = node->src[0]->ne[0];
            const int ne01 = node->src[0]->ne[1];
            cl_kernel k = backend_ctx->kernel_mul_mat_q4_0_f32_sg16_add_norm;
            CL_CHECK(clSetKernelArg(k,  0, sizeof(cl_mem),   &extra0->q));
            CL_CHECK(clSetKernelArg(k,  1, sizeof(cl_mem),   &extra0->d));
            CL_CHECK(clSetKernelArg(k,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(k,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(k,  4, sizeof(cl_mem),   &memx));
            CL_CHECK(clSetKernelArg(k,  5, sizeof(cl_ulong), &offx));
            CL_CHECK(clSetKernelArg(k,  6, sizeof(cl_mem),   &memr));
            CL_CHECK(clSetKernelArg(k,  7, sizeof(cl_ulong), &offr));
            CL_CHECK(clSetKernelArg(k,  8, sizeof(cl_mem),   &memw));
            CL_CHECK(clSetKernelArg(k,  9, sizeof(cl_ulong), &offw));
            CL_CHECK(clSetKernelArg(k, 10, sizeof(cl_mem),   &memy));
            CL_CHECK(clSetKernelArg(k, 11, sizeof(cl_ulong), &offy));
            CL_CHECK(clSetKernelArg(k, 12, sizeof(cl_mem),   &backend_ctx->gemv_norm_cnt));
            CL_CHECK(clSetKernelArg(k, 13, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(k, 14, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(k, 15, sizeof(int),      &norm_nth));
            CL_CHECK(clSetKernelArg(k, 16, sizeof(float),    &eps));
            size_t global_work_size[] = { (size_t)CEIL_DIV(ne01, rows)*nth, 1, 1 };
            size_t local_work_size[]  = { nth, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(k, 3, global_work_size, local_work_size, mul);
            done[i] = done[i + 1] = done[i + 2] = done[i + 3] = true;
            return true;
        }
    }
    int groups[3] = { 0, 0, 0 };
    for (int m = 0; m < n; m++) {
        groups[m] = CEIL_DIV(mats[m]->src[0]->ne[1], rows);
    }
    const int g1 = groups[0];
    const int g2 = groups[0] + groups[1];

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    const int ne00 = node->src[0]->ne[0];

    for (int m = 0; m < 3; m++) {
        ggml_tensor * t = mats[m] ? mats[m] : mats[0];
        ggml_tensor_extra_cl_q4_0 * extra0 = (ggml_tensor_extra_cl_q4_0 *)t->src[0]->extra;
        cl_mem   memd;
        cl_ulong offsetd;
        ggml_cl_tensor_mem(m == 0 && add ? add : t, &memd, &offsetd);
        int ne01 = t->src[0]->ne[1];
        CL_CHECK(clSetKernelArg(kernel, m*5 + 0, sizeof(cl_mem),   &extra0->q));
        CL_CHECK(clSetKernelArg(kernel, m*5 + 1, sizeof(cl_mem),   &extra0->d));
        CL_CHECK(clSetKernelArg(kernel, m*5 + 2, sizeof(cl_mem),   &memd));
        CL_CHECK(clSetKernelArg(kernel, m*5 + 3, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, m*5 + 4, sizeof(int),      &ne01));
    }
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &g1));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &g2));
    if (kernel == backend_ctx->kernel_mul_mat_q4_0_f32_sg16_multi) {
        cl_mem   memr = extra1->data_device;
        cl_ulong offr = 0;
        if (res) {
            ggml_cl_tensor_mem(res, &memr, &offr);
        }
        const int has_res = res != nullptr;
        CL_CHECK(clSetKernelArg(kernel, 20, sizeof(cl_mem),   &memr));
        CL_CHECK(clSetKernelArg(kernel, 21, sizeof(cl_ulong), &offr));
        CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &has_res));
    }

    size_t global_work_size[] = { (size_t)(groups[0] + groups[1] + groups[2])*nth, 1, 1 };
    size_t local_work_size[]  = { nth, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, add ? add : mats[0]);

    for (int m = 0; m < n; m++) {
        done[std::find(cgraph->nodes, cgraph->nodes + cgraph->n_nodes, mats[m]) - cgraph->nodes] = true;
    }
    if (add) {
        done[i + 1] = true;
    }
    return true;
}

// mul_mat(k, q) -> soft_max -> mul_mat(v, p) for a single query token, as one kernel on Mali.
static bool ggml_cl_can_fuse_attn_decode(const ggml_backend_opencl_context * backend_ctx, const ggml_cgraph * cgraph, int i) {
    // the three outputs have different shapes, so check the subgraph instead of a plain op chain
    const enum ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT };
    const int outputs[] = { i + 2 };
    // the kernel keeps q, the scores of up to 4096 keys and 64 partial sums in local memory
    if (backend_ctx->kernel_attn_decode == nullptr || backend_ctx->local_mem_size < (256 + 4096 + 64)*sizeof(float) ||
        !ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1)) {
        return false;
    }
    const ggml_tensor * kq  = cgraph->nodes[i];
    const ggml_tensor * sm  = cgraph->nodes[i+1];
    const ggml_tensor * kqv = cgraph->nodes[i+2];
    const ggml_tensor * k   = kq->src[0];
    const ggml_tensor * q   = kq->src[1];
    const ggml_tensor * v   = kqv->src[0];
    const ggml_tensor * m   = sm->src[1];

    float max_bias;
    memcpy(&max_bias, sm->op_params + 1, sizeof(float));

    const int64_t D    = k->ne[0];
    const int64_t n_kv = k->ne[1];
    return sm->src[0] == kq && kqv->src[1] == sm && sm->src[2] == nullptr && max_bias == 0.0f &&
        k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && q->type == GGML_TYPE_F32 &&
        kq->type == GGML_TYPE_F32 && sm->type == GGML_TYPE_F32 && kqv->type == GGML_TYPE_F32 &&
        q->ne[1] == 1 && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 &&
        q->ne[0] == D && D % 8 == 0 && D <= 256 && n_kv <= 4096 &&
        k->ne[2] > 0 && q->ne[2] % k->ne[2] == 0 &&
        v->ne[0] == n_kv && v->ne[1] == D && v->ne[2] == k->ne[2] &&
        k->nb[0] == sizeof(ggml_fp16_t) && v->nb[0] == sizeof(ggml_fp16_t) && q->nb[0] == sizeof(float) &&
        kqv->ne[0] == D && kqv->ne[1] == 1 && kqv->ne[2] == q->ne[2] && kqv->nb[0] == sizeof(float) &&
        (m == nullptr || ((m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_F32) && m->ne[0] == n_kv && m->ne[2] == 1 && m->ne[3] == 1));
}

static void ggml_cl_attn_decode_fused(ggml_backend_t backend, const ggml_tensor * kq, const ggml_tensor * sm, ggml_tensor * kqv) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    const ggml_tensor * k = kq->src[0];
    const ggml_tensor * q = kq->src[1];
    const ggml_tensor * v = kqv->src[0];
    const ggml_tensor * m = sm->src[1];

    ggml_tensor_extra_cl * extra_k = (ggml_tensor_extra_cl *)k->extra;
    ggml_tensor_extra_cl * extra_q = (ggml_tensor_extra_cl *)q->extra;
    ggml_tensor_extra_cl * extra_v = (ggml_tensor_extra_cl *)v->extra;
    ggml_tensor_extra_cl * extra_d = (ggml_tensor_extra_cl *)kqv->extra;
    ggml_tensor_extra_cl * extra_m = m ? (ggml_tensor_extra_cl *)m->extra : nullptr;

    cl_ulong offset_k = extra_k->offset + k->view_offs;
    cl_ulong offset_q = extra_q->offset + q->view_offs;
    cl_ulong offset_v = extra_v->offset + v->view_offs;
    cl_ulong offset_d = extra_d->offset + kqv->view_offs;
    cl_ulong offset_m = extra_m ? extra_m->offset + m->view_offs : 0;
    cl_mem   mem_m    = extra_m ? extra_m->data_device : nullptr;

    float scale;
    memcpy(&scale, sm->op_params + 0, sizeof(float));

    const int D        = k->ne[0];
    const int n_kv     = k->ne[1];
    const int n_head   = q->ne[2];
    const int r2       = n_head / k->ne[2];
    const int mask_f16 = m && m->type == GGML_TYPE_F16;

    cl_kernel kernel = backend_ctx->kernel_attn_decode;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra_k->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset_k));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_ulong), &k->nb[1]));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &k->nb[2]));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra_q->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset_q));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &q->nb[2]));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),   &mem_m));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &offset_m));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &mask_f16));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_mem),   &extra_v->data_device));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &offset_v));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &v->nb[1]));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &v->nb[2]));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_mem),   &extra_d->data_device));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &offset_d));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &kqv->nb[2]));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &D));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &n_kv));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(float),    &scale));

    const size_t nth = 128;
    size_t global_work_size[] = { (size_t)n_head*nth, 1, 1 };
    size_t local_work_size[]  = { nth, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, kqv);
}


// Kernels must not use a buffer mapped for writing (OpenCL specification; on Mali the CPU then reads stale data): the host
// allocations a graph uses are unmapped for it, which also makes the CPU's writes visible to the GPU. Returns those it unmapped.
static std::vector<ggml_cl_host_alloc *> ggml_cl_host_unmap_graph(const ggml_cgraph * cgraph) {
    std::vector<ggml_cl_host_alloc *> unmapped;
    if (g_cl_host_count.load(std::memory_order_acquire) == 0) {
        return unmapped;
    }
    std::lock_guard<std::mutex> lock(g_cl_host_mutex);
    auto unmap = [&unmapped](const ggml_tensor * t) {
        ggml_cl_host_alloc * a = ggml_cl_host_alloc_candidate(t) ? ggml_cl_host_find_locked(t->data) : nullptr;
        if (a == nullptr || a->read_only) {
            return;
        }
        // weights are written only while they are loaded: from their first use on they stay mapped for reading
        if (a->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            CL_CHECK(clEnqueueUnmapMemObject(a->queue, a->mem, a->base, 0, nullptr, nullptr));
            cl_int err;
            void * p = clEnqueueMapBuffer(a->queue, a->mem, CL_TRUE, CL_MAP_READ, 0, a->size, 0, nullptr, nullptr, &err);
            CL_CHECK(err);
            if (p != a->base) {
                GGML_ABORT("ggml_opencl: host weights of %zu bytes were mapped again at %p instead of %p; set GGML_OPENCL_DISABLE_HOST_BUFFER=1",
                           a->size, p, (void *) a->base);
            }
            a->read_only = true;
            return;
        }
        if (a->mapped) {
            CL_CHECK(clEnqueueUnmapMemObject(a->queue, a->mem, a->base, 0, nullptr, nullptr));
            a->mapped = false;
            unmapped.push_back(a);
        }
    };
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        unmap(node);
        for (int j = 0; j < GGML_MAX_SRC && node->src[j]; j++) {
            unmap(node->src[j]);
        }
    }
    return unmapped;
}

// Maps the host allocations a graph unmapped back for the CPU, after the queue has finished. Other allocations on the same
// queue may be in use by a graph of another context. The tensors in them hold CPU addresses, so a mapping at another
// address cannot be used. The blocking maps wait for the queue without the lock: these allocations belong to the graph.
static void ggml_cl_host_map(const std::vector<ggml_cl_host_alloc *> & allocs) {
    for (ggml_cl_host_alloc * a : allocs) {
        cl_int err;
        void * p = clEnqueueMapBuffer(a->queue, a->mem, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, a->size, 0, nullptr, nullptr, &err);
        CL_CHECK(err);
        if (p != a->base) {
            GGML_ABORT("ggml_opencl: a host buffer of %zu bytes was mapped again at %p instead of %p, the tensors in it are lost; "
                       "set GGML_OPENCL_DISABLE_HOST_BUFFER=1", a->size, p, (void *) a->base);
        }
    }
    std::lock_guard<std::mutex> lock(g_cl_host_mutex);
    for (ggml_cl_host_alloc * a : allocs) {
        a->mapped = true;
    }
}

// A buffer of the host buffer type that does not fit falls back to CPU memory, and the scheduler plans a graph before it
// allocates the compute buffers: an op here can then get an input in CPU memory that the kernels cannot reach. Such inputs
// are uploaded for the graph, with their extra pointing to the copy until the graph has been enqueued.
struct ggml_cl_uploads {
    std::vector<std::pair<ggml_tensor *, void *>> extras;  // tensors whose extra was replaced, and the old extra
    std::vector<std::unique_ptr<ggml_tensor_extra_cl>> copies;
};

static void ggml_cl_upload_cpu_inputs(ggml_backend_opencl_context * backend_ctx, const ggml_cgraph * cgraph, ggml_cl_uploads & up) {
    std::vector<ggml_tensor *> inputs;
    {
        std::lock_guard<std::mutex> lock(g_cl_host_mutex);
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            for (int j = 0; j < GGML_MAX_SRC && node->src[j]; j++) {
                ggml_tensor * src  = node->src[j];
                ggml_tensor * base = src->view_src ? src->view_src : src;
                // device buffers (most sources) first: this runs before the first kernel of every graph
                if (base->buffer != nullptr && base->buffer->buft->iface.get_name != ggml_backend_opencl_buffer_type_get_name &&
                    base->data != nullptr && ggml_backend_buffer_is_host(base->buffer) && ggml_nbytes(base) != 0 &&
                    ggml_cl_host_find_locked(base->data) == nullptr) {
                    inputs.push_back(src);
                }
            }
        }
    }
    if (inputs.empty()) {
        return;
    }
    static std::atomic<bool> logged { false };
    if (!logged.exchange(true)) {
        GGML_LOG_WARN("ggml_opencl: a graph reads tensors in CPU memory (host memory was short), they are copied for it\n");
    }
    for (ggml_tensor * src : inputs) {
        ggml_tensor * base = src->view_src ? src->view_src : src;
        ggml_tensor_extra_cl * copy = nullptr;
        for (size_t k = 0; k < up.extras.size() && copy == nullptr; k++) {
            if (up.extras[k].first == base) {
                copy = (ggml_tensor_extra_cl *) base->extra;
            }
        }
        if (copy == nullptr) {
            cl_int err;
            cl_mem mem = clCreateBuffer(backend_ctx->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ggml_nbytes(base), base->data, &err);
            CL_CHECK(err);
            up.copies.push_back(std::make_unique<ggml_tensor_extra_cl>());
            copy = up.copies.back().get();
            copy->data_device = mem;
            copy->offset      = 0;
            copy->actual_size = ggml_nbytes(base);
            up.extras.emplace_back(base, base->extra);
            base->extra = copy;
        }
        if (src != base && src->extra != copy) {
            up.extras.emplace_back(src, src->extra);
            src->extra = copy;
        }
    }
}

// the kernels hold their own references to the copies, which are freed when they have run
static void ggml_cl_upload_release(ggml_cl_uploads & up) {
    for (auto it = up.extras.rbegin(); it != up.extras.rend(); ++it) {
        it->first->extra = it->second;
    }
    for (const auto & copy : up.copies) {
        CL_CHECK(clReleaseMemObject(copy->data_device));
    }
}

// uses of a tensor in the whole graph (views count as uses of their source); 0 if the graph does not have it
static int32_t ggml_cl_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos) || cgraph->visited_hash_set.keys[pos] != t) {
        return 0;
    }
    return cgraph->use_counts[pos];
}


// GATED_DELTA_NET + the CPY of its final state into the recurrent cache: the GDN kernel writes the state straight to the
// cache rows and the CPY is skipped (upstream Metal / CUDA / SYCL do the same). Returns the CPY or nullptr; *skip: the
// node count from the GDN to the CPY.
static const ggml_tensor * ggml_cl_gdn_cache_cpy(const ggml_cgraph * cgraph, int node_idx, int * skip) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_get_op_params_i32(gdn, 0) != 1) {
        return nullptr;
    }
    // the CPY must be the next node the graph loop computes: nothing reads the cache or the state part in between
    int j = node_idx + 1;
    for (; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_is_empty(n) || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_VIEW ||
            n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        break;
    }
    if (j >= cgraph->n_nodes) {
        return nullptr;
    }
    const ggml_tensor * cpy = cgraph->nodes[j];
    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return nullptr;
    }
    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const ggml_tensor * src = cpy->src[0];
    const ggml_tensor * sd  = cpy->src[1];
    // the source is the whole state part of this GDN's output
    if (src->view_src != gdn || src->view_offs != (size_t) (S_v*H*n_tokens*n_seqs)*sizeof(float) || !ggml_is_contiguous(src) ||
        ggml_nelements(src) != S_v*S_v*H*n_seqs) {
        return nullptr;
    }
    if (sd->type != GGML_TYPE_F32 || !ggml_is_contiguous(sd) || ggml_nelements(sd) != ggml_nelements(src) ||
        sd->buffer == nullptr || gdn->buffer == nullptr || sd->buffer->buft != gdn->buffer->buft) {
        return nullptr;
    }
    // the GDN then leaves the state part of its output unwritten: the CPY must be its only reader
    if (ggml_cl_use_count(cgraph, src) != 1) {
        return nullptr;
    }
    // each work-group reads the old state of its columns before it writes them: the cache rows may be the state input
    // itself, but must not overlap it otherwise, nor any other input
    const ggml_tensor * s = gdn->src[5];
    if (ggml_cl_tensors_overlap(s, sd)) {
        cl_mem ms, md;
        cl_ulong os, od;
        ggml_cl_tensor_mem(s, &ms, &os);
        ggml_cl_tensor_mem(sd, &md, &od);
        if (ms != md || os != od || !ggml_is_contiguous(s) || ggml_nbytes(s) != ggml_nbytes(sd)) {
            return nullptr;
        }
    }
    for (int k = 0; k < GGML_MAX_SRC; ++k) {
        if (k != 5 && gdn->src[k] != nullptr && ggml_cl_tensors_overlap(gdn->src[k], sd)) {
            return nullptr;
        }
    }
    *skip = j - node_idx;
    return cpy;
}

// the next node from j on that the graph loop computes (skipping views and empty nodes), or n_nodes
static int ggml_cl_next_run_node(const ggml_cgraph * cgraph, int j) {
    for (; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_is_empty(n) || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_VIEW ||
            n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        break;
    }
    return j;
}

// true if x and y are the same f32 elements in the same order: same memory and offset, and the strides given match
static bool ggml_cl_same_mem(const ggml_tensor * x, const ggml_tensor * y) {
    cl_mem mx, my;
    cl_ulong ox, oy;
    ggml_cl_tensor_mem(x, &mx, &ox);
    ggml_cl_tensor_mem(y, &my, &oy);
    return mx == my && ox == oy;
}

// One token of the short conv: CONCAT(state, transpose(x), dim 0) at node_idx, then (optionally) the CPY of its last
// d_conv - 1 columns into the cache, SSM_CONV (d_conv 4) of it and (optionally) SILU of that, as the next nodes the loop
// computes. Runs them as one kernel and returns the index of the last node taken, or -1 (nothing run).
static int ggml_cl_conv_dec(ggml_backend_t backend, const ggml_cgraph * cgraph, int node_idx) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * cat = cgraph->nodes[node_idx];
    if (backend_ctx->kernel_ssm_conv_cat_dec == nullptr || cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 0 ||
        cat->type != GGML_TYPE_F32 || (cat->flags & GGML_TENSOR_FLAG_OUTPUT) || cat->ne[0] != 4 || cat->ne[3] != 1 ||
        cat->ne[1] % 4 != 0 || !ggml_is_contiguous(cat)) {
        return -1;
    }
    const ggml_tensor * st = cat->src[0];
    const ggml_tensor * xt = cat->src[1];
    if (st->type != GGML_TYPE_F32 || xt->type != GGML_TYPE_F32 || st->ne[0] != 3 || xt->ne[0] != 1 || st->nb[0] != sizeof(float)) {
        return -1;
    }
    const int64_t C   = cat->ne[1];
    const int64_t n_s = cat->ne[2];

    int j = ggml_cl_next_run_node(cgraph, node_idx + 1);
    const ggml_tensor * cpy = nullptr;
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_CPY) {
        cpy = cgraph->nodes[j];
        const ggml_tensor * last = cpy->src[0];
        const ggml_tensor * cd   = cpy->src[1];
        if ((cpy->flags & GGML_TENSOR_FLAG_OUTPUT) || last->op != GGML_OP_VIEW || last->view_src != cat ||
            last->view_offs != sizeof(float) || last->ne[0] != 3 || last->ne[1] != C || last->ne[2] != n_s ||
            last->nb[1] != cat->nb[1] || last->nb[2] != cat->nb[2] || ggml_cl_use_count(cgraph, last) != 1 ||
            cd->type != GGML_TYPE_F32 || ggml_nelements(cd) != 3*C*n_s || cd->ne[0] != 3*C || cd->nb[0] != sizeof(float) ||
            (n_s > 1 && cd->ne[1] != n_s)) {
            return -1;
        }
        j = ggml_cl_next_run_node(cgraph, j + 1);
    }
    if (j >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * conv = cgraph->nodes[j];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cat || conv->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) ||
        conv->ne[0] != C || conv->ne[1] != 1 || conv->ne[2] != n_s) {
        return -1;
    }
    const ggml_tensor * w = conv->src[1];
    if (w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != C || w->nb[0] != sizeof(float)) {
        return -1;
    }
    // nothing else reads the concat result: it is not written
    if (ggml_cl_use_count(cgraph, cat) != (cpy ? 2 : 1)) {
        return -1;
    }
    int last_idx = j;
    const ggml_tensor * silu = nullptr;
    {
        const int k = ggml_cl_next_run_node(cgraph, j + 1);
        if (k < cgraph->n_nodes && !(conv->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_cl_use_count(cgraph, conv) == 1) {
            const ggml_tensor * u = cgraph->nodes[k];
            if (u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == GGML_UNARY_OP_SILU && u->src[0] == conv &&
                u->type == GGML_TYPE_F32 && ggml_is_contiguous(u) && ggml_are_same_shape(u, conv)) {
                silu = u;
                last_idx = k;
            }
        }
    }
    const ggml_tensor * out = silu ? silu : conv;

    // a work-item reads its own channels before it writes them: the cache rows may be the state itself, and the output
    // may be x itself (same elements in the same order); no other overlap
    if (cpy) {
        const ggml_tensor * cd = cpy->src[1];
        if (ggml_cl_tensors_overlap(st, cd) &&
            !(ggml_cl_same_mem(st, cd) && st->nb[1] == 3*sizeof(float) && (n_s == 1 || st->nb[2] == cd->nb[1]))) {
            return -1;
        }
        if (ggml_cl_tensors_overlap(xt, cd) || ggml_cl_tensors_overlap(w, cd) || ggml_cl_tensors_overlap(out, cd)) {
            return -1;
        }
    }
    if (ggml_cl_tensors_overlap(xt, out) &&
        !(ggml_cl_same_mem(xt, out) && xt->nb[1] == sizeof(float) && (n_s == 1 || xt->nb[2] == out->nb[2]))) {
        return -1;
    }
    if (ggml_cl_tensors_overlap(st, out) || ggml_cl_tensors_overlap(w, out)) {
        return -1;
    }

    cl_mem m_st, m_x, m_w, m_c, m_o;
    cl_ulong o_st, o_x, o_w, o_c, o_o;
    ggml_cl_tensor_mem(st, &m_st, &o_st);
    ggml_cl_tensor_mem(xt, &m_x, &o_x);
    ggml_cl_tensor_mem(w, &m_w, &o_w);
    ggml_cl_tensor_mem(out, &m_o, &o_o);
    cl_ulong nbc1 = 0;
    if (cpy) {
        ggml_cl_tensor_mem(cpy->src[1], &m_c, &o_c);
        nbc1 = cpy->src[1]->nb[1];
    } else {
        m_c = m_o; o_c = o_o;
    }
    const cl_ulong nbs1 = st->nb[1], nbs2 = st->nb[2], nbx1 = xt->nb[1], nbx2 = xt->nb[2], nbw1 = w->nb[1], nbo2 = out->nb[2];
    const int n_c4  = (int) (C/4);
    const int flags = (cpy ? 1 : 0) | (silu ? 4 : 2);

    cl_kernel k = backend_ctx->kernel_ssm_conv_cat_dec;
    CL_CHECK(clSetKernelArg(k,  0, sizeof(cl_mem),   &m_st));
    CL_CHECK(clSetKernelArg(k,  1, sizeof(cl_ulong), &o_st));
    CL_CHECK(clSetKernelArg(k,  2, sizeof(cl_ulong), &nbs1));
    CL_CHECK(clSetKernelArg(k,  3, sizeof(cl_ulong), &nbs2));
    CL_CHECK(clSetKernelArg(k,  4, sizeof(cl_mem),   &m_x));
    CL_CHECK(clSetKernelArg(k,  5, sizeof(cl_ulong), &o_x));
    CL_CHECK(clSetKernelArg(k,  6, sizeof(cl_ulong), &nbx1));
    CL_CHECK(clSetKernelArg(k,  7, sizeof(cl_ulong), &nbx2));
    CL_CHECK(clSetKernelArg(k,  8, sizeof(cl_mem),   &m_w));
    CL_CHECK(clSetKernelArg(k,  9, sizeof(cl_ulong), &o_w));
    CL_CHECK(clSetKernelArg(k, 10, sizeof(cl_ulong), &nbw1));
    CL_CHECK(clSetKernelArg(k, 11, sizeof(cl_mem),   &m_c));
    CL_CHECK(clSetKernelArg(k, 12, sizeof(cl_ulong), &o_c));
    CL_CHECK(clSetKernelArg(k, 13, sizeof(cl_ulong), &nbc1));
    CL_CHECK(clSetKernelArg(k, 14, sizeof(cl_mem),   &m_o));
    CL_CHECK(clSetKernelArg(k, 15, sizeof(cl_ulong), &o_o));
    CL_CHECK(clSetKernelArg(k, 16, sizeof(cl_ulong), &nbo2));
    CL_CHECK(clSetKernelArg(k, 17, sizeof(cl_mem),   &m_o));
    CL_CHECK(clSetKernelArg(k, 18, sizeof(cl_ulong), &o_o));
    CL_CHECK(clSetKernelArg(k, 19, sizeof(cl_ulong), &nbo2));
    CL_CHECK(clSetKernelArg(k, 20, sizeof(int),      &n_c4));
    CL_CHECK(clSetKernelArg(k, 21, sizeof(int),      &flags));
    size_t gws[] = {(size_t) (n_c4 + 63)/64*64, (size_t) n_s, 1};
    size_t lws[] = {64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(k, 3, gws, lws, const_cast<ggml_tensor *>(out));
    return last_idx;
}


// t is in OpenCL memory of this backend (a device buffer or a host allocation it maps)
static bool ggml_cl_has_mem(const ggml_tensor * t) {
    return ggml_cl_host_alloc_of(t) != nullptr || (t->extra != nullptr && !ggml_cl_in_cpu_repack(t));
}

// the offset of t in its OpenCL memory is a multiple of 16 (whole float4 from the start)
static bool ggml_cl_mem_aligned16(const ggml_tensor * t) {
    cl_mem m;
    cl_ulong o;
    ggml_cl_tensor_mem(t, &m, &o);
    return o % 16 == 0;
}

// RMS_NORM of x at node i and SCALE of it as the next node the loop computes (ggml_scale(ggml_rms_norm(x, eps), s)), in
// the form kernel_rms_norm_scale2 takes: f32 rows of whole float4 at 16-byte aligned addresses, the RMS_NORM output used
// only by the SCALE, a contiguous SCALE output. Returns the index of the SCALE, or -1.
static int ggml_cl_rms_scale_at(const ggml_cgraph * cgraph, int i) {
    if (i >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * rms = cgraph->nodes[i];
    if (rms->op != GGML_OP_RMS_NORM || rms->type != GGML_TYPE_F32 || (rms->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_cl_use_count(cgraph, rms) != 1) {
        return -1;
    }
    const int j = ggml_cl_next_run_node(cgraph, i + 1);
    if (j >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * sc = cgraph->nodes[j];
    const ggml_tensor * x  = rms->src[0];
    if (sc->op != GGML_OP_SCALE || sc->src[0] != rms || sc->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(sc, x) || !ggml_is_contiguous(sc) || x->ne[0] % 4 != 0 || x->nb[0] != sizeof(float) ||
        x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || x->nb[3] % 16 != 0 || !ggml_cl_has_mem(x) || !ggml_cl_has_mem(sc) ||
        !ggml_cl_mem_aligned16(x) || !ggml_cl_mem_aligned16(sc)) {
        return -1;
    }
    return j;
}

// The l2 norms of q and k in a gated delta net layer: RMS_NORM and SCALE at node_idx and the next node the loop computes,
// and the same for a second tensor of the same shape and strides when its RMS_NORM is the next node after that. Runs them
// as kernel_rms_norm_scale2, which has the arithmetic of the kernels of the unfused nodes (kernel_rms_norm, then
// kernel_scale_f32_4), and returns the index of the last node taken, or -1 (nothing run).
static int ggml_cl_rms_norm_scale(ggml_backend_t backend, const ggml_cgraph * cgraph, int node_idx) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    if (backend_ctx->kernel_rms_norm_scale2 == nullptr) {
        return -1;
    }
    const int j0 = ggml_cl_rms_scale_at(cgraph, node_idx);
    if (j0 < 0) {
        return -1;
    }
    const ggml_tensor * r0 = cgraph->nodes[node_idx];
    const ggml_tensor * x0 = r0->src[0];
    const ggml_tensor * s0 = cgraph->nodes[j0];
    // a work-group reads its rows of x again after the sum: the outputs must not overlap any input
    if (ggml_cl_tensors_overlap(s0, x0)) {
        return -1;
    }
    const ggml_tensor * r1 = nullptr;
    const ggml_tensor * x1 = nullptr;
    const ggml_tensor * s1 = nullptr;
    int last = j0;
    {
        const int i1 = ggml_cl_next_run_node(cgraph, j0 + 1);
        const int j1 = ggml_cl_rms_scale_at(cgraph, i1);
        if (j1 >= 0) {
            const ggml_tensor * r = cgraph->nodes[i1];
            const ggml_tensor * x = r->src[0];
            const ggml_tensor * s = cgraph->nodes[j1];
            if (ggml_are_same_shape(x0, x) && x0->nb[1] == x->nb[1] && x0->nb[2] == x->nb[2] && x0->nb[3] == x->nb[3] &&
                !ggml_cl_tensors_overlap(s, x0) && !ggml_cl_tensors_overlap(s, x) && !ggml_cl_tensors_overlap(s0, x) &&
                !ggml_cl_tensors_overlap(s, s0)) {
                r1 = r; x1 = x; s1 = s;
                last = j1;
            }
        }
    }
    const int nt = s1 ? 2 : 1;
    if (!s1) {
        r1 = r0; x1 = x0; s1 = s0;
    }

    float eps0, eps1;
    memcpy(&eps0, r0->op_params, sizeof(float));
    memcpy(&eps1, r1->op_params, sizeof(float));
    const float sc0 = ggml_get_op_params_f32(s0, 0), b0 = ggml_get_op_params_f32(s0, 1);
    const float sc1 = ggml_get_op_params_f32(s1, 0), b1 = ggml_get_op_params_f32(s1, 1);

    const int ne00 = x0->ne[0];
    const int ne01 = x0->ne[1];
    const int ne02 = x0->ne[2];
    const int ne03 = x0->ne[3];
    const cl_ulong nb01 = x0->nb[1], nb02 = x0->nb[2], nb03 = x0->nb[3];

    // the work-group size and subgroup size of ggml_cl_rms_norm
    const int nth = 64;
    size_t sgs;
    if (backend_ctx->gpu_family == ADRENO) {
        sgs = 64;
    } else if (backend_ctx->gpu_family == INTEL) {
        sgs = 32;
    } else {
        sgs = 16;
    }

    cl_mem m_x0, m_x1, m_s0, m_s1;
    cl_ulong o_x0, o_x1, o_s0, o_s1;
    ggml_cl_tensor_mem(x0, &m_x0, &o_x0);
    ggml_cl_tensor_mem(x1, &m_x1, &o_x1);
    ggml_cl_tensor_mem(s0, &m_s0, &o_s0);
    ggml_cl_tensor_mem(s1, &m_s1, &o_s1);
    const int zero = 0;

    cl_kernel k = backend_ctx->kernel_rms_norm_scale2;
    CL_CHECK(clSetKernelArg(k,  0, sizeof(cl_mem),   &m_x0));
    CL_CHECK(clSetKernelArg(k,  1, sizeof(cl_ulong), &o_x0));
    CL_CHECK(clSetKernelArg(k,  2, sizeof(cl_mem),   &m_x1));
    CL_CHECK(clSetKernelArg(k,  3, sizeof(cl_ulong), &o_x1));
    CL_CHECK(clSetKernelArg(k,  4, sizeof(cl_mem),   &m_s0));
    CL_CHECK(clSetKernelArg(k,  5, sizeof(cl_ulong), &o_s0));
    CL_CHECK(clSetKernelArg(k,  6, sizeof(cl_mem),   &m_s1));
    CL_CHECK(clSetKernelArg(k,  7, sizeof(cl_ulong), &o_s1));
    CL_CHECK(clSetKernelArg(k,  8, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(k,  9, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(k, 10, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(k, 11, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(k, 12, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(k, 13, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(k, 14, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(k, 15, sizeof(float),    &eps0));
    CL_CHECK(clSetKernelArg(k, 16, sizeof(float),    &sc0));
    CL_CHECK(clSetKernelArg(k, 17, sizeof(float),    &b0));
    CL_CHECK(clSetKernelArg(k, 18, sizeof(float),    &eps1));
    CL_CHECK(clSetKernelArg(k, 19, sizeof(float),    &sc1));
    CL_CHECK(clSetKernelArg(k, 20, sizeof(float),    &b1));
    CL_CHECK(clSetKernelArg(k, 21, sizeof(int),      &zero));
    CL_CHECK(clSetKernelArg(k, 22, sizeof(float)*nth/sgs, NULL));

    size_t gws[] = {(size_t) ne01*nth, (size_t) ne02, (size_t) ne03*nt};
    size_t lws[] = {(size_t) nth, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(k, 3, gws, lws, const_cast<ggml_tensor *>(s1));
    return last;
}

// The gate of a gated delta net layer: ADD of a row at node_idx, SOFTPLUS and MUL by a row as the next nodes the loop
// computes (softplus(alpha + dt_bias) * a). Runs them as kernel_add_softplus_mul_row_f32_4, which has the arithmetic of the
// kernels of the unfused nodes (kernel_add_row, kernel_softplus_f32_4, kernel_mul_row), and returns the index of the MUL,
// or -1 (nothing run).
static int ggml_cl_add_softplus_mul(ggml_backend_t backend, const ggml_cgraph * cgraph, int node_idx) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * add = cgraph->nodes[node_idx];
    if (backend_ctx->kernel_add_softplus_mul_row_f32_4 == nullptr || add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 ||
        (add->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cl_use_count(cgraph, add) != 1) {
        return -1;
    }
    const int j = ggml_cl_next_run_node(cgraph, node_idx + 1);
    if (j >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * sp = cgraph->nodes[j];
    if (sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0] != add ||
        sp->type != GGML_TYPE_F32 || (sp->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cl_use_count(cgraph, sp) != 1) {
        return -1;
    }
    const int k = ggml_cl_next_run_node(cgraph, j + 1);
    if (k >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * mul = cgraph->nodes[k];
    if (mul->op != GGML_OP_MUL || mul->src[0] != sp || mul->type != GGML_TYPE_F32) {
        return -1;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * m = mul->src[1];
    const int64_t ne0 = a->ne[0];
    // the kernels of the unfused nodes: kernel_add_row (a contiguous, b a contiguous row), kernel_softplus_f32_4 (contiguous,
    // whole float4), kernel_mul_row (m a contiguous row); here both rows have ne0 values
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32 || ne0 % 4 != 0 ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(m) || !ggml_is_contiguous(add) ||
        !ggml_is_contiguous(sp) || !ggml_is_contiguous(mul) || ggml_nelements(b) != ne0 || ggml_nelements(m) != ne0 ||
        !ggml_are_same_shape(add, a) || !ggml_are_same_shape(mul, a) ||
        !ggml_cl_has_mem(a) || !ggml_cl_has_mem(b) || !ggml_cl_has_mem(m) || !ggml_cl_has_mem(mul) ||
        !ggml_cl_mem_aligned16(a) || !ggml_cl_mem_aligned16(b) || !ggml_cl_mem_aligned16(m) || !ggml_cl_mem_aligned16(mul)) {
        return -1;
    }
    // a work-item reads its own float4 of a before it writes it: the output may be a itself; no other overlap
    if ((ggml_cl_tensors_overlap(mul, a) && !ggml_cl_same_mem(mul, a)) || ggml_cl_tensors_overlap(mul, b) ||
        ggml_cl_tensors_overlap(mul, m)) {
        return -1;
    }

    cl_mem m_a, m_b, m_m, m_d;
    cl_ulong o_a, o_b, o_m, o_d;
    ggml_cl_tensor_mem(a, &m_a, &o_a);
    ggml_cl_tensor_mem(b, &m_b, &o_b);
    ggml_cl_tensor_mem(m, &m_m, &o_m);
    ggml_cl_tensor_mem(mul, &m_d, &o_d);
    const int ne4 = (int) (ne0/4);

    cl_kernel kr = backend_ctx->kernel_add_softplus_mul_row_f32_4;
    CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &m_a));
    CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_ulong), &o_a));
    CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_mem),   &m_b));
    CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_ulong), &o_b));
    CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_mem),   &m_m));
    CL_CHECK(clSetKernelArg(kr, 5, sizeof(cl_ulong), &o_m));
    CL_CHECK(clSetKernelArg(kr, 6, sizeof(cl_mem),   &m_d));
    CL_CHECK(clSetKernelArg(kr, 7, sizeof(cl_ulong), &o_d));
    CL_CHECK(clSetKernelArg(kr, 8, sizeof(int),      &ne4));

    const size_t n = (size_t) ggml_nelements(a)/4;
    size_t gws[] = {n, 1, 1};
    size_t lws[] = {64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kr, 1, gws, n % 64 != 0 && !backend_ctx->non_uniform_workgroups ? nullptr : lws,
                                        const_cast<ggml_tensor *>(mul));
    return k;
}

// SILU of z at node_idx and the MUL of g by it as the next node the loop computes (the gated output of a gated delta net
// layer, g * silu(z)). Runs them as kernel_silu_mul_f32_4, which has the arithmetic of the kernels of the unfused nodes
// (kernel_silu_4, then one fp32 product in kernel_mul or kernel_mul_row), and returns the index of the MUL, or -1.
static int ggml_cl_silu_mul(ggml_backend_t backend, const ggml_cgraph * cgraph, int node_idx) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * silu = cgraph->nodes[node_idx];
    if (backend_ctx->kernel_silu_mul_f32_4 == nullptr || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        silu->type != GGML_TYPE_F32 || (silu->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cl_use_count(cgraph, silu) != 1) {
        return -1;
    }
    const int k = ggml_cl_next_run_node(cgraph, node_idx + 1);
    if (k >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * mul = cgraph->nodes[k];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || (mul->src[0] == silu) == (mul->src[1] == silu)) {
        return -1;
    }
    const ggml_tensor * z = silu->src[0];
    const ggml_tensor * g = mul->src[0] == silu ? mul->src[1] : mul->src[0];
    // kernel_silu_4: z and its output contiguous, whole float4; the MUL: g of the same shape (no broadcast)
    if (z->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || ggml_nelements(z) % 4 != 0 || !ggml_is_contiguous(z) ||
        !ggml_is_contiguous(silu) || !ggml_is_contiguous(g) || !ggml_is_contiguous(mul) || !ggml_are_same_shape(g, z) ||
        !ggml_are_same_shape(mul, z) || !ggml_cl_has_mem(z) || !ggml_cl_has_mem(g) || !ggml_cl_has_mem(mul) ||
        !ggml_cl_mem_aligned16(z) || !ggml_cl_mem_aligned16(g) || !ggml_cl_mem_aligned16(mul)) {
        return -1;
    }
    // a work-item reads its own float4 of z and g before it writes it: the output may be either of them; no other overlap
    if ((ggml_cl_tensors_overlap(mul, z) && !ggml_cl_same_mem(mul, z)) || (ggml_cl_tensors_overlap(mul, g) && !ggml_cl_same_mem(mul, g))) {
        return -1;
    }

    cl_mem m_z, m_g, m_d;
    cl_ulong o_z, o_g, o_d;
    ggml_cl_tensor_mem(z, &m_z, &o_z);
    ggml_cl_tensor_mem(g, &m_g, &o_g);
    ggml_cl_tensor_mem(mul, &m_d, &o_d);
    const int zero = 0;

    cl_kernel kr = backend_ctx->kernel_silu_mul_f32_4;
    CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &m_z));
    CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_ulong), &o_z));
    CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_mem),   &m_g));
    CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_ulong), &o_g));
    CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_mem),   &m_d));
    CL_CHECK(clSetKernelArg(kr, 5, sizeof(cl_ulong), &o_d));
    CL_CHECK(clSetKernelArg(kr, 6, sizeof(int),      &zero));

    const size_t n = (size_t) ggml_nelements(z)/4;
    size_t gws[] = {n, 1, 1};
    size_t lws[] = {64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kr, 1, gws, n % 64 != 0 && !backend_ctx->non_uniform_workgroups ? nullptr : lws,
                                        const_cast<ggml_tensor *>(mul));
    return k;
}

static ggml_status ggml_backend_opencl_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph);

// a graph that uses host memory returns when it has finished, with the memory mapped for the CPU again
static ggml_status ggml_backend_opencl_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
#if defined(__ANDROID__)
    // the thread keeps the fast cores: between graphs it samples and enqueues the next graph, and Android moves a thread
    // that mostly waits for the GPU to slow cores
    ggml_cl_pin_self pin(true);
#else
    ggml_cl_pin_self pin;
#endif

    const std::vector<ggml_cl_host_alloc *> unmapped = ggml_cl_host_unmap_graph(cgraph);
    ggml_cl_uploads uploads;
    ggml_cl_upload_cpu_inputs((ggml_backend_opencl_context *) backend->context, cgraph, uploads);
    const ggml_status status = ggml_backend_opencl_graph_compute_impl(backend, cgraph);
    ggml_cl_upload_release(uploads);
    if (!unmapped.empty()) {
        ggml_cl_host_map(unmapped);
    }
    return status;
}

static ggml_status ggml_backend_opencl_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    // submit work while the rest of the graph is enqueued (Mali starts the queue only on a flush; the Arm OpenCL guide
    // recommends an early first flush on all its GPUs): flushes after nodes 2, 4, ..., 32, so that the GPU starts on the
    // first kernels instead of waiting for 64 nodes at the start of every graph, then every 64 nodes
    const int flush_every = 64;

    std::vector<bool> done;
    if ((backend_ctx->kernel_mul_mat_q4_0_f32_8x_flat_multi != nullptr || backend_ctx->kernel_mul_mv_q4_K_f32_flat_multi != nullptr) &&
        !backend_ctx->disable_fusion) {
        done.assign(cgraph->n_nodes, false);
    }

    // a MUL_MAT may reuse the fp16 activation image of the previous one when both read the same src1 and no node
    // in between writes to it (Q/K/V and gate/up)
    std::vector<bool> act_reuse;
    if (backend_ctx->kernel_mul_mm_f16_img != nullptr) {
        act_reuse.assign(cgraph->n_nodes, false);
        const ggml_tensor * last = nullptr;
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (node->op == GGML_OP_MUL_MAT) {
                act_reuse[i] = node->src[1] == last;
                last = node->src[1];
            } else if (last != nullptr && ggml_cl_tensors_overlap(node, last)) {
                last = nullptr;
            }
        }
    }
    // a MUL_MAT_ID on the fp16 GEMM may reuse the expert sort of the previous MUL_MAT_ID when both read the same ids (gate, up,
    // down), and its gathered input rows when both also read the same src1 (gate and up), if no node in between writes to
    // them; a MUL_MAT in between may overwrite the activation image
    std::vector<uint8_t> moe_reuse;
    if (backend_ctx->kernel_mul_mm_f16_img_moe != nullptr) {
        moe_reuse.assign(cgraph->n_nodes, 0);
        const ggml_tensor * last_ids  = nullptr;
        const ggml_tensor * last_src1 = nullptr;
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (node->op == GGML_OP_MUL_MAT_ID) {
                moe_reuse[i] = node->src[2] == last_ids ? (node->src[1] == last_src1 ? 2 : 1) : 0;
                last_ids  = node->src[2];
                last_src1 = node->src[1];
                continue;
            }
            if (node->op == GGML_OP_MUL_MAT) {
                last_src1 = nullptr;
            }
            if (last_ids != nullptr && ggml_cl_tensors_overlap(node, last_ids)) {
                last_ids = nullptr;
            }
            if (last_src1 != nullptr && ggml_cl_tensors_overlap(node, last_src1)) {
                last_src1 = nullptr;
            }
        }
    }
    backend_ctx->moe_sorted_ids    = nullptr;
    backend_ctx->moe_gathered_src1 = nullptr;
    backend_ctx->moe_reuse         = 0;

    backend_ctx->f16_act_src = nullptr;
    backend_ctx->fai_bounds_mask = nullptr;

    // nodes that ran as a part of an earlier node (ggml_cl_attn_prompt_node)
    std::vector<bool> attn_skip(cgraph->n_nodes, false);
    backend_ctx->vt_ok_idx = nullptr;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        // the image stays valid over nodes that are not matmuls and over matmuls that already ran with an earlier node (a node
        // that writes over the image's src1 makes act_reuse false for the next matmul on it)
        if (!act_reuse.empty() && !act_reuse[i] && node->op == GGML_OP_MUL_MAT && (done.empty() || !done[i])) {
            backend_ctx->f16_act_src = nullptr;
        }

        // NOTE: this may oversynchronize by synchronizing with
        //       backends/devices which don't compute 'cgraph's
        //       dependencies.
        sync_with_other_backends(backend);

        if (flush_every > 0 && i > 0 && (i % flush_every == 0 || (i < flush_every && (i & (i - 1)) == 0 && i >= 2))) {
            CL_CHECK(clFlush(backend_ctx->queue));
        }

        if (!done.empty()) {
            if (done[i]) {
                continue;
            }
            if (backend_ctx->kernel_mul_mat_q4_0_f32_8x_flat_multi != nullptr && ggml_cl_is_q4_0_gemv(node) &&
                ggml_cl_q4_0_gemv_multi(backend, cgraph, i, done)) {
                continue;
            }
            if (ggml_cl_is_q4_K_gemv(backend_ctx, node) && ggml_cl_q4_K_gemv_multi(backend, cgraph, i, done)) {
                continue;
            }
            if (node->op == GGML_OP_MUL_MAT && !backend_ctx->disable_f16_matmul && ggml_cl_mul_mat_f16_img_multi(backend_ctx, cgraph, i, done)) {
                continue;
            }
        }

        if (ggml_is_empty(node) || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE) {
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        if (ggml_cl_attn_prompt_node(backend, cgraph, i, attn_skip)) {
            continue;
        }

        if (!backend_ctx->disable_fusion && node->op == GGML_OP_CONCAT) {
            const int last = ggml_cl_conv_dec(backend, cgraph, i);
            if (last >= 0) {
                i = last;
                continue;
            }
        }

        if (!backend_ctx->disable_fusion) {
            int last = -1;
            if (node->op == GGML_OP_RMS_NORM) {
                last = ggml_cl_rms_norm_scale(backend, cgraph, i);
            } else if (node->op == GGML_OP_ADD) {
                last = ggml_cl_add_softplus_mul(backend, cgraph, i);
            } else if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SILU) {
                last = ggml_cl_silu_mul(backend, cgraph, i);
            }
            if (last >= 0) {
                i = last;
                continue;
            }
        }

        if (!backend_ctx->disable_fusion && node->op == GGML_OP_GATED_DELTA_NET) {
            int skip = 0;
            const ggml_tensor * cpy = ggml_cl_gdn_cache_cpy(cgraph, i, &skip);
            if (cpy != nullptr) {
                ggml_cl_gated_delta_net(backend, node, cpy->src[1]);
                i += skip;
                continue;
            }
        }

        if (!backend_ctx->disable_fusion && ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD })) {
            ggml_opencl_op_norm_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
        if (!backend_ctx->disable_fusion && ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_GROUP_NORM, GGML_OP_MUL, GGML_OP_ADD })) {
            ggml_opencl_op_group_norm_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
        // Fuse the MoE combine: router-weight mul + cross-expert add chain ->
        // one weighted-sum-across-experts kernel.
        // Fold the gpt-oss MoE bias epilogue: add_id(gate_bias) + add_id(up_bias) +
        // glu(swiglu_oai) -> one kernel, leaving the two matmuls as their own dispatches.
        // Both add_ids are in-place passes over a tensor the GLU reads again, so this
        // drops two full read+write passes per layer. Opt out GGML_OPENCL_FUSE_MOE_BIAS_GLU=0.
        if (backend_ctx->fuse_moe_bias_glu && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse_moe_bias_glu(cgraph, i)) {
            ggml_cl_moe_bias_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2],
                                       cgraph->nodes[i+3], cgraph->nodes[i+4]);
            i += 4;
            continue;
        }

        // Fold the MoE down-projection bias into the combine: add_id(down_bias) + the whole
        // combine subgraph -> one kernel. Checked before the plain combine arm so the longer
        // pattern wins. Opt out GGML_OPENCL_FUSE_MOE_BIAS_COMBINE=0.
        if (backend_ctx->fuse_moe_bias_combine && backend_ctx->fuse_moe_combine &&
            !backend_ctx->disable_fusion) {
            const ggml_tensor * bias_combine_out = nullptr;
            if (ggml_opencl_can_fuse_moe_bias_combine(cgraph, i, &bias_combine_out)) {
                ggml_cl_moe_bias_combine_fused(backend, node, cgraph->nodes[i+1], bias_combine_out);
                i += 2 * (int)node->ne[1];   // ADD_ID + MUL + k VIEWs + (k-1) ADDs
                continue;
            }
        }

        if (backend_ctx->fuse_moe_combine && !backend_ctx->disable_fusion) {
            const ggml_tensor * combine_out = nullptr;
            if (ggml_opencl_can_fuse_moe_combine(cgraph, i, &combine_out)) {
                ggml_cl_moe_combine_fused(backend, node, combine_out);
                i += 2 * (int)node->ne[1] - 1;   // skip the k VIEWs + (k-1) ADDs
                continue;
            }
        }

        if (!backend_ctx->disable_fusion && ggml_cl_can_fuse_attn_decode(backend_ctx, cgraph, i)) {
            ggml_cl_attn_decode_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }

        // Fuse rms_norm + mul(weight) + add(residual). Checked before the
        // rms_norm+mul fuse so the 3-op pattern wins over its 2-op prefix.
        // Default on, opt-out GGML_OPENCL_FUSE_RMS_ADD=0.
        if (!backend_ctx->disable_fusion && backend_ctx->fuse_rms_add &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD })) {
            ggml_opencl_op_rms_norm_mul_add_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
        if (!backend_ctx->disable_fusion && ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
            ggml_opencl_op_rms_norm_fused(backend, node, cgraph->nodes[i+1]);
            i++;
            continue;
        }
        // Fuse mul_mat(Wg,x) + mul_mat(Wu,x) + glu - fold the FFN's two decode
        // GEMVs and the GLU into one dispatch. q4_K only (guarded below); the
        // fused kernel uses the same accumulation/reduction order and the same
        // scalar GLU formula -> coherent. Default on, opt-out GGML_OPENCL_FUSE_MM_GLU=0.
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // The fused executor (ggml_cl_mul_mat_q4_k_glu_fused) is image-path /
        // Adreno-only (GGML_ABORT on the non-Adreno #else); gate the dispatch to
        // match so the FFN GLU subgraph stays dormant on Intel/other drivers.
        if (backend_ctx->fuse_mm_glu && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU })) {
            ggml_cl_mul_mat_q4_K_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
#endif

        backend_ctx->moe_reuse = moe_reuse.empty() ? 0 : moe_reuse[i];
        bool ok = ggml_cl_compute_forward(backend, node);
        backend_ctx->moe_reuse = 0;
        if (!ok) {
            GGML_LOG_ERROR("%s: error: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
        }
        GGML_ASSERT(ok);
    }

    return GGML_STATUS_SUCCESS;
}

// The optimized gemm and gemv kernels are used for large matrices without batch.
// tensor is the quantized weights matrix.
static bool ggml_opencl_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    ggml_backend_opencl_device_context * dev_ctx     = (ggml_backend_opencl_device_context *)dev->context;
    ggml_backend_opencl_context *        backend_ctx = dev_ctx->backend_ctx;

    // reject ops that match the opfilter regex
    if (dev_ctx->opfilter && std::regex_match(std::string(ggml_op_desc(op)), *dev_ctx->opfilter)) {
        return false;
    }
    if (backend_ctx->self_check_failed) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
            return true;
        case GGML_OP_GET_ROWS:
            switch (op->src[0]->type) {
                case GGML_TYPE_I32:
                    return op->type == GGML_TYPE_I32;
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                    return true;
                case GGML_TYPE_Q4_0:
#ifdef GGML_OPENCL_SOA_Q
                    // We do not support flattened Q4_0 (and possibly other Q's)
                    return false;
#else // GGML_OPENCL_SOA_Q
                    return true;
#endif // GGML_OPENCL_SOA_Q
                default:
                    return false;
            }
        case GGML_OP_SET_ROWS:
            {
                // TODO: add support
                // ref: https://github.com/ggml-org/llama.cpp/pull/14274
#pragma message("TODO: implement BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL support (https://github.com/ggml-org/llama.cpp/pull/14661)")
                if (op->src[0]->type != GGML_TYPE_F32) {
                    return false;
                }
                switch (op->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_0:
                        return (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
                    default:
                        return false;
                }
            }
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            if (ggml_cl_cpy_q_supported(backend_ctx, op)) {
                return true;
            }
            switch (op->src[0]->type) {
                case GGML_TYPE_F32:
                    switch (op->type) {
                        case GGML_TYPE_I32:
                        case GGML_TYPE_F16:
                        case GGML_TYPE_F32:
                            return true;
                        default:
                            return false;
                    }
                case GGML_TYPE_F16:
                    switch (op->type) {
                        case GGML_TYPE_F16:
                        case GGML_TYPE_F32:
                            return true;
                        default:
                            return false;
                    }
                case GGML_TYPE_I32:
                    switch (op->type) {
                        case GGML_TYPE_F32:
                        case GGML_TYPE_I32:
                            return true;
                        default:
                            return false;
                    }
                default:
                    return false;
            }
        case GGML_OP_SET: {
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_I32) &&
                    op->type == op->src[0]->type &&
                    op->type == op->src[1]->type;
        }
        case GGML_OP_SCALE:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   op->src[0]->type == op->type && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_ADD:
            if (op->type == GGML_TYPE_F16) {
                const bool src0_ok = op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32;
                const bool src1_ok = op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32;
                if (src0_ok && src1_ok) {
                    return true;
                }
            }
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SUB:
            return (op->src[0]->type == op->src[1]->type) &&
                   (op->src[0]->type == op->type) &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_LOG:
            return op->src[0]->type == op->type && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                    ggml_is_contiguous(op->src[0]);
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_SILU:
                    return op->src[0]->type == op->type &&
                           (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
                case GGML_UNARY_OP_XIELU:
                    for (int64_t ne : op->src[0]->ne) {
                        if (ne > INT_MAX) {
                            return false;
                        }
                    }
                    return op->src[0]->type == op->type &&
                           (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                    return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
                case GGML_UNARY_OP_SIGMOID:
                    return op->src[0]->type == op->type &&
                           (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16);
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_EXP:
                    // Adreno F16 exp/expm1 overflow even post-half->float convert.
                    return op->src[0]->type == GGML_TYPE_F32;
                case GGML_UNARY_OP_EXPM1:
                    return op->src[0]->type == GGML_TYPE_F32;
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
                case GGML_UNARY_OP_SOFTPLUS:
                    return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_is_contiguous_1(op->src[0]) && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
                default:
                    return false;
            }
        case GGML_OP_TRI:
            return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
        case GGML_OP_FILL:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && ggml_is_contiguous(op);
        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32;
        case GGML_OP_CLAMP:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX:
        case GGML_OP_NORM:
            return true;
        case GGML_OP_RMS_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && op->ne[0] % 4 == 0 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_REPEAT:
            switch (op->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_I32:
                case GGML_TYPE_I16:
                case GGML_TYPE_BF16:
                    return op->src[0]->type == op->type;
                default:
                    return false;
            }
        case GGML_OP_PAD:
            // TODO: add circular padding support for opencl, see https://github.com/ggml-org/llama.cpp/pull/16985
            if (ggml_get_op_params_i32(op, 8) != 0) {
                return false;
            }
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE: {
            ggml_scale_mode mode = (ggml_scale_mode)(ggml_get_op_params_i32(op, 0) & 0xFF);
            const bool antialias = (ggml_scale_mode)(ggml_get_op_params_i32(op, 0) & GGML_SCALE_FLAG_ANTIALIAS);
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   (mode == GGML_SCALE_MODE_NEAREST || mode == GGML_SCALE_MODE_BILINEAR) && !antialias;
        }
        case GGML_OP_CONV_2D:
            return (op->src[0]->type == GGML_TYPE_F16 && op->src[1]->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16) ||
                   (op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) ||
                   (op->src[0]->type == GGML_TYPE_F16 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
        case GGML_OP_CONV_2D_DW:
            return op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) &&
                   op->src[1]->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_SSM_CONV:
            return (op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
        case GGML_OP_SSM_SCAN: {
                if (op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32 ||
                    op->src[1]->type != GGML_TYPE_F32 || op->src[2]->type != GGML_TYPE_F32 ||
                    op->src[3]->type != GGML_TYPE_F32 || op->src[4]->type != GGML_TYPE_F32 ||
                    op->src[5]->type != GGML_TYPE_F32 || op->src[6]->type != GGML_TYPE_I32) {
                    return false;
                }

                const int64_t d_state = op->src[0]->ne[0];
                return d_state >= 1 && d_state <= 256 && (d_state & (d_state - 1)) == 0;
            }
        case GGML_OP_GATED_DELTA_NET:
            {
                // Match the Vulkan backend: only F32 -> F32, S_v in {16, 32, 64, 128}.
                if (op->src[0]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                    return false;
                }
                const int64_t S_v = op->src[2]->ne[0];
                return S_v == 16 || S_v == 32 || S_v == 64 || S_v == 128;
            }
        case GGML_OP_CONCAT:
            {
                const ggml_type t = op->src[0]->type;
                return op->src[1]->type == t && op->type == t &&
                       !ggml_is_quantized(t) && ggml_blck_size(t) == 1 &&
                       (ggml_type_size(t) == 1 || ggml_type_size(t) == 2 ||
                        ggml_type_size(t) == 4 || ggml_type_size(t) == 8);
            }
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_MUL_MAT:
            if (ggml_prec_get_src(op, 1) == GGML_PREC_BF16 || ggml_prec_get_src(op, 1) == GGML_PREC_F32) {
                return false;
            }
            if (ggml_cl_mul_mat_can_use_fwht(backend_ctx, op)) {
                return true;
            }
            if (op->src[0]->type == GGML_TYPE_F16) {
                return true;
            } else if (op->src[0]->type == GGML_TYPE_BF16) {
                return true;
            } else if (op->src[0]->type == GGML_TYPE_F32) {
                return op->src[1]->type == GGML_TYPE_F32;
            } else if (op->src[0]->type == GGML_TYPE_Q1_0) {
                return op->src[1]->type == GGML_TYPE_F32;
            } else if (op->src[0]->type == GGML_TYPE_Q4_0) {
                // Non-contig src0 routes through on-device dequant-to-f16.
                return op->src[1]->type == GGML_TYPE_F32;
            } else if (op->src[0]->type == GGML_TYPE_IQ2_XXS) {
                const ggml_tensor * weight = op->src[0]->view_src;
                if (weight && ggml_cl_iq2_xxs_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_IQ2_XS) {
                const ggml_tensor * weight = op->src[0]->view_src;
                if (weight && ggml_cl_iq2_xs_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_IQ2_S) {
                const ggml_tensor * weight = op->src[0]->view_src;
                if (weight && ggml_cl_iq2_s_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_Q2_0) {
                const ggml_tensor * weight = op->src[0]->view_src;
                if (weight && ggml_cl_q2_0_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_IQ1_S) {
                const ggml_tensor * weight = op->src[0]->view_src;
                if (weight && ggml_cl_iq1_s_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_IQ1_M) {
                const ggml_tensor * weight = op->src[0]->view_src;
                if (weight && ggml_cl_iq1_m_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_IQ3_S) {
                const ggml_tensor * weight = op->src[0]->view_src;
                if (weight && ggml_cl_iq3_s_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_IQ3_XXS) {
                const ggml_tensor * weight = op->src[0]->view_src;
                if (weight && ggml_cl_iq3_xxs_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_IQ4_XS) {
                const ggml_tensor * weight = op->src[0]->view_src;
                if (weight && ggml_cl_iq4_xs_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_Q3_K) {
                const ggml_tensor * weight = op->src[0]->view_src;
                if (weight && ggml_cl_q3_k_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_Q2_K) {
                const ggml_tensor * weight = op->src[0]->view_src;
                if (weight && ggml_cl_q2_k_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_Q4_1 ||
                       op->src[0]->type == GGML_TYPE_Q5_0  || op->src[0]->type == GGML_TYPE_Q5_1 ||
                       op->src[0]->type == GGML_TYPE_MXFP4 ||
                       op->src[0]->type == GGML_TYPE_IQ4_NL ||
                       op->src[0]->type == GGML_TYPE_Q4_K  ||
                       op->src[0]->type == GGML_TYPE_Q5_K  ||
                       op->src[0]->type == GGML_TYPE_Q6_K) {
                // The E031.41 compiler (usually with A7x) miscompiles the flat K-quant
                // GEMV kernels (kernel_mul_mv_q*_K_f32_flat) and makes lm_head run much
                // slower than it should. So, make it fallback to CPU to preserve performance
                // for this compiler series.
                static const char * a7x_lmhead_env = getenv("GGML_OPENCL_A7X_LMHEAD_CPU");
                static const bool   a7x_lmhead_cpu = (a7x_lmhead_env == nullptr || a7x_lmhead_env[0] != '0');
                if (a7x_lmhead_cpu &&
                    backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X &&
                    (op->src[0]->type == GGML_TYPE_Q4_K || op->src[0]->type == GGML_TYPE_Q5_K ||
                     op->src[0]->type == GGML_TYPE_Q6_K) &&
                    op->src[0]->ne[1] >= 32768) {   // vocab-scale weight; no FFN/attn weight is this tall
                    return false;
                }
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_Q8_0) {
                // ggml_cl_mul_mat_q8_0_f32_adreno now honors src1/dst view_offs (the
                // activation sub-buffer starts at offset1 and the kernels take offsetd),
                // so a broadcast q8_0 matmul (src1 batch > src0 batch, e.g. Qwen3.5-9B-UD
                // / Qwen3.6-35B q8_0 GDN ssm_out) runs on GPU via the per-slice broadcast
                // iteration in ggml_cl_mul_mat. No special-casing needed.
                return op->src[1]->type == GGML_TYPE_F32;
            }
            return false;
        case GGML_OP_MUL_MAT_ID:
            if (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) {
                return op->src[1]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
                       op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && op->src[1]->nb[0] == sizeof(float) &&
                       op->nb[0] == sizeof(float) && op->src[0]->ne[0] <= INT_MAX - 256 && op->ne[0] <= INT_MAX - 64 &&
                       op->src[1]->ne[1] <= INT_MAX && op->ne[1] <= INT_MAX && op->ne[2] <= INT_MAX - 64;
            }
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if ((ggml_prec_get_src(op, 1) == GGML_PREC_BF16 || ggml_prec_get_src(op, 1) == GGML_PREC_F32) &&
                use_adreno_moe_kernels(backend_ctx, op->src[0])) {
                return false;
            }
#endif
            if (op->src[0]->type == GGML_TYPE_Q4_0 ||
                op->src[0]->type == GGML_TYPE_Q8_0 ||
                op->src[0]->type == GGML_TYPE_MXFP4) {
                if (op->src[1]->type == GGML_TYPE_F32) {
                    return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
                }
            }
#ifdef GGML_OPENCL_SOA_Q
            // q4_1 on the 16-wide kernel family (llama-quantize's Q4_0 keeps a few expert tensors in q4_1)
            if (op->src[0]->type == GGML_TYPE_Q4_1 && backend_ctx->kernel_mul_mv_id_q4_1_f32_flat != nullptr &&
                op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                return true;
            }
            // q4_K, q5_K and q6_K on the same family (Q4_K_M / Q5_K_M MoE models)
            {
                const ggml_type t = op->src[0]->type;
                const cl_kernel k = t == GGML_TYPE_Q4_K ? backend_ctx->kernel_mul_mv_id_q4_K_f32_flat :
                                    t == GGML_TYPE_Q5_K ? backend_ctx->kernel_mul_mv_id_q5_K_f32_flat :
                                    t == GGML_TYPE_Q6_K ? backend_ctx->kernel_mul_mv_id_q6_K_f32_flat : nullptr;
                if (k != nullptr && op->src[1]->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
            }
#endif
            // q4_0, q8_0 and mxfp4 have general MUL_MAT_ID support,
            // the quantizations here currently do not - they are only supported by Adreno with certain shapes
            if (op->src[0]->type == GGML_TYPE_Q4_1 ||
                op->src[0]->type == GGML_TYPE_Q5_0 ||
                op->src[0]->type == GGML_TYPE_Q5_1 ||
                op->src[0]->type == GGML_TYPE_Q4_K ||
                op->src[0]->type == GGML_TYPE_Q5_K ||
                op->src[0]->type == GGML_TYPE_Q6_K) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
                if (op->src[1]->type == GGML_TYPE_F32) {
                    return use_adreno_moe_kernels(backend_ctx, op->src[0])
                        && ggml_is_contiguous(op->src[0])
                        && ggml_is_contiguous(op->src[1]);
                }
#endif
                return false;
            }
            return false;
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ROPE: {
            const int mode = ((const int32_t *) op->op_params)[2];
            if (!ggml_rope_get_truncate(op)) {
                return false;
            }
            const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
            const bool is_vision = mode == GGML_ROPE_TYPE_VISION;
            if (is_mrope && !is_vision) {
                if (op->src[0]->type == GGML_TYPE_F32 ||
                    op->src[0]->type == GGML_TYPE_F16) {
                    return true;
                }
                return false;
            }
            if (is_vision) {
                if (op->src[0]->type == GGML_TYPE_F32 ||
                    op->src[0]->type == GGML_TYPE_F16) {
                    return true;
                }
                return false;
            }
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        }
        case GGML_OP_SOLVE_TRI:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_IM2COL:
            return true;
        case GGML_OP_IM2COL_3D:
            return true;
        case GGML_OP_ARGMAX:
            ggml_cl_load_kernels_argmax(backend_ctx);
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
                   backend_ctx->get_kernel_workgroup_size(backend_ctx->argmax.kernel_argmax_f32_i32) >= 64;
        case GGML_OP_LIGHTNING_INDEXER:
            return op->src[0]->type == GGML_TYPE_F32 &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_BF16) &&
                   op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F16 &&
                   op->src[0]->nb[0] == sizeof(float) && op->src[1]->nb[0] == ggml_type_size(op->src[1]->type) &&
                   op->src[2]->nb[0] == sizeof(float) && op->src[3]->nb[0] == sizeof(ggml_fp16_t);
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32;
        case GGML_OP_TOP_K_MASK:
            return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                op->src[0]->type == op->type &&
                op->src[0]->nb[0] == ggml_type_size(op->type) && op->nb[0] == ggml_type_size(op->type) &&
                op->src[1]->type == GGML_TYPE_I32 &&
                (!op->src[2] || op->src[2]->type == GGML_TYPE_F32) &&
                (!op->src[3] || op->src[3]->type == GGML_TYPE_I32) &&
                (!op->src[4] || op->src[4]->type == GGML_TYPE_I32);
        case GGML_OP_ARGSORT: {
            ggml_cl_load_kernels_argsort(backend_ctx);

            cl_kernel kernel = backend_ctx->argsort.kernel_argsort_f32_i32;
            int max_workgroup_size = backend_ctx->get_kernel_workgroup_size(kernel);

            int cols = 1;
            while (cols < op->ne[0]) {
                cols *= 2;
            }

            return cols <= max_workgroup_size && op->src[0]->type == GGML_TYPE_F32;
        }
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_CUMSUM: {
            // ggml_cl_cumsum handles rows of up to nth*nth elements
            const size_t max_wg = backend_ctx->kernels_loaded ?
                backend_ctx->get_kernel_workgroup_size(backend_ctx->cumsum.kernel_cumsum_blk) : backend_ctx->max_workgroup_size;
            const int64_t nth = ggml_cl_cumsum_max_nth(backend_ctx, max_wg);
            if (op->src[0]->ne[0] > nth*nth) {
                return false;
            }
        }
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            for (int i = 0; i < (op->op == GGML_OP_DSV4_HC_PRE ? 2 : 4); ++i) {
                if (op->src[i] && op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT: {
            // K/V row lists and bias are not supported
            if (op->src[5] != nullptr || ggml_flash_attn_ext_has_bias(op)) {
                return false;
            }
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if (use_fa_bin_kernels_prefill(backend_ctx, op->src[0], op->src[1], op->src[2])) {
                return true;
            }
#endif
            // GPUs without a flash attention kernel here run it on the fp16 image GEMM
            if (!ggml_cl_vendor_params_for(backend_ctx->gpu_family).flash_attn) {
                return ggml_cl_fa_img_supported(backend_ctx, op);
            }
            // Some E17 compilers crash while building FA kernels.
            if (adreno_e17_compiler_quirks(backend_ctx)) {
                return false;
            }
            const ggml_tensor * q = op->src[0];
            const ggml_tensor * k = op->src[1];
            const ggml_tensor * v = op->src[2];

            const int dk = q->ne[0];
            const int dv = v->ne[0];

            const struct { int dk; int dv; } supported_dims[] = {
                { 40,  40}, { 64,  64}, { 80,  80}, { 96,  96},
                {112, 112}, {128, 128}, {192, 128},
                {192, 192}, {256, 256},
                {512, 512},
            };

            bool dims_supported = false;
            for (size_t i = 0; i < sizeof(supported_dims)/sizeof(supported_dims[0]); ++i) {
                if (supported_dims[i].dk == dk && supported_dims[i].dv == dv) {
                    dims_supported = true;
                    break;
                }
            }
            if (!dims_supported) {
                return false;
            }

            const bool is_f32_f32  = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 &&
                                     v->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
            const bool is_f16_f16  = q->type == GGML_TYPE_F16 && k->type == GGML_TYPE_F16 &&
                                     v->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16;
            const bool is_f32_f16  = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 &&
                                     v->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F32;

            const bool is_f32_q8_0 = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q8_0 &&
                                     v->type == GGML_TYPE_Q8_0 && op->type == GGML_TYPE_F32 &&
                                     dk % 32 == 0 && dv % 32 == 0;
            const bool is_f32_q4_0 = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q4_0 &&
                                     v->type == GGML_TYPE_Q4_0 && op->type == GGML_TYPE_F32 &&
                                     dk % 32 == 0 && dv % 32 == 0;

            // A7X (Adreno 740, compiler E031.41) SIGSEGVs inside clBuildProgram
            // building the flash_attn programs whose KV path is mixed-type or
            // dequantized - f32_f16, q8_0, q4_0 (reproduced at DK=40 and DK=64; it
            // is DK-independent). It is a driver crash, not codegen-wrong-output, so
            // it cannot be caught in-process (fatal=false only handles clean compile
            // errors). The uniform f16_f16 / f32_f32 programs compile fine on this
            // compiler, so decline only the KV-convert variants; ggml then runs
            // those (f16-KV / quant-KV) attention layers on the CPU backend.
            // Negative compiler carve-out, same idiom as the Intel DK=512 decline
            // below and the X1E driver-quirk guards.
            if (backend_ctx && backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X &&
                (is_f32_f16 || is_f32_q8_0 || is_f32_q4_0)) {
                return false;
            }

            // Asymmetric KV: host-dequants both sides to F32, uses f32 kernel.
            auto is_kv_type_ok = [](ggml_type t) {
                return t == GGML_TYPE_F16 || t == GGML_TYPE_F32 ||
                       t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0;
            };
            const bool is_f32_asym = q->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                                     k->type != v->type &&
                                     is_kv_type_ok(k->type) && is_kv_type_ok(v->type);

            const bool kv_combo_ok = is_f32_f32 || is_f16_f16 || is_f32_f16 ||
                                         is_f32_q8_0 || is_f32_q4_0 || is_f32_asym;
            if (!kv_combo_ok) {
                return false;
            }

            // Some compilers for A7x (Adreno 740, compiler E031.41) crashes when
            // building FA kernels with mixed or quant types (f32_f16, f32_q8_0, f32_q4_0)
            // Here we skip all A7x for these kernels to avoid crash
            if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X &&
                (is_f32_f16 || is_f32_q8_0 || is_f32_q4_0)) {
                return false;
            }

            if (dk == 512) {
                if (backend_ctx->gpu_family == INTEL) {
                    return false;
                }
                if (!is_f32_f16) {
                    return false;
                }
                if (q->ne[1] == 1) {
                    const char * decode_env = getenv("GGML_OPENCL_FA_DK512_DECODE");
                    const int64_t gqa = k->ne[2] > 0 ? q->ne[2] / k->ne[2] : 0;
                    // GQA 2 and 16 decode on the X2E MQ kernels (see mq_decode_x2e in ggml_cl_flash_attn)
                    const bool gqa_ok = gqa == 4 || gqa == 8 ||
                                        (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E && (gqa == 2 || gqa == 16));
                    if ((decode_env && decode_env[0] == '0') ||
                        backend_ctx->gpu_family != ADRENO || k->ne[2] <= 0 ||
                        !gqa_ok || q->ne[2] % k->ne[2] != 0 ||
                        !ggml_opencl_ensure_fa_f32_f16_vec_512(backend_ctx)) {
                        return false;
                    }
                } else {
                    return ggml_opencl_supports_fa_prefill_512(backend_ctx, op);
                }
            }
            return true;
        }
        default:
            return false;
    }
}

// Forward declaration - implementation appears later in the file.

static ggml_guid_t ggml_backend_opencl_guid() {
    static ggml_guid guid = { 0xde, 0xe0, 0x70, 0xa2, 0x73, 0x4e, 0x4d, 0xbc, 0xb0, 0xc7, 0x4f, 0xd4, 0x6d, 0x4e, 0x90, 0xfe };
    return &guid;
}

// Single-token graphs: a q4_0 or q4_K GEMV and the later GEMVs of the same type on the same input vector (the Q, K and V
// projections) are moved next to each other before the graph is allocated, so their outputs get separate memory and
// ggml_cl_q4_0_gemv_multi / ggml_cl_q4_K_gemv_multi run them in one launch. The other single-token GEMVs on that input (of
// another weight type) follow, so that the norm + rope chains after the projections stay together for
// ggml_cl_qkv_norm_rope. Only a node that reads nothing computed between its old and new place moves, so the values do not
// change. GGML_OPENCL_DISABLE_GRAPH_OPTIMIZE=1 keeps the order and the allocation as they were.
static void ggml_backend_opencl_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    static const bool disabled = getenv("GGML_OPENCL_DISABLE_GRAPH_OPTIMIZE") != nullptr;
    const bool q4_0_multi = backend_ctx->kernel_mul_mat_q4_0_f32_8x_flat_multi != nullptr;
    if (disabled || (!q4_0_multi && backend_ctx->kernel_mul_mv_q4_K_f32_flat_multi == nullptr) || backend_ctx->disable_fusion) {
        return;
    }
    // the weight type of a GEMV that a multi launch takes, GGML_TYPE_COUNT for other nodes
    auto gemv_type = [&](const ggml_tensor * t) {
        if (q4_0_multi && ggml_cl_is_q4_0_gemv(t)) {
            return GGML_TYPE_Q4_0;
        }
        return ggml_cl_is_q4_K_gemv(backend_ctx, t) ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT;
    };
    auto same_input = [&](const ggml_tensor * a, const ggml_tensor * b) {
        return gemv_type(b) == gemv_type(a) && b->src[1] == a->src[1] && b->src[0]->ne[0] == a->src[0]->ne[0];
    };
    // a single-token GEMV of any weight type
    auto is_gemv = [](const ggml_tensor * t) {
        return t->op == GGML_OP_MUL_MAT && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_nrows(t->src[1]) == 1;
    };
    // a single-token GEMV on the input of a of a type no multi launch takes (GEMVs of the multi types group at their own)
    auto other_input = [&](const ggml_tensor * a, const ggml_tensor * b) {
        return is_gemv(b) && gemv_type(b) == GGML_TYPE_COUNT && b->src[1] == a->src[1] && b->src[0]->ne[0] == a->src[0]->ne[0];
    };
    // whether t reads node, directly or through views
    auto reads = [](const ggml_tensor * t, const ggml_tensor * node) {
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            for (const ggml_tensor * src = t->src[s]; src != nullptr; src = src->view_src) {
                if (src == node) {
                    return true;
                }
            }
        }
        return false;
    };
    ggml_tensor ** nodes = cgraph->nodes;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (!is_gemv(nodes[i])) {
            continue;
        }
        const bool multi = gemv_type(nodes[i]) != GGML_TYPE_COUNT;
        // the multi kernels take up to three matrices
        int n = 1;
        while (multi && n < 3 && i + n < cgraph->n_nodes && same_input(nodes[i], nodes[i + n])) {
            n++;
        }
        // pass 0: the GEMVs of the multi group, pass 1: the other GEMVs on the same input (three projections in all),
        // not between the gate and up GEMVs and the GLU after them
        for (int pass = multi ? 0 : 1; pass < 2; pass++) {
            if (pass == 1 && n == 2 && i + 2 < cgraph->n_nodes && nodes[i + 2]->op == GGML_OP_GLU &&
                reads(nodes[i + 2], nodes[i]) && reads(nodes[i + 2], nodes[i + 1])) {
                break;
            }
            for (int j = i + n; j < cgraph->n_nodes && j <= i + 32 && n < 3; j++) {
                ggml_tensor * cand = nodes[j];
                if (pass == 0 ? !same_input(nodes[i], cand) : !other_input(nodes[i], cand)) {
                    continue;
                }
                bool dep = false;
                for (int k = i + n; k < j && !dep; k++) {
                    dep = reads(cand, nodes[k]);
                }
                if (dep) {
                    continue;
                }
                memmove(&nodes[i + n + 1], &nodes[i + n], (size_t)(j - i - n)*sizeof(ggml_tensor *));
                nodes[i + n] = cand;
                n++;
            }
        }
        i += n - 1;
    }
    // the residual ADD after a GEMV and the GLU after the gate and up GEMVs are written by the GEMV launch while other
    // work-groups still read the input vector: it stays allocated until they are computed, so that their outputs never
    // take its memory (the multi functions refuse an overlap). For q4_0 only the 16-wide kernel fuses them.
    if (params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i + 1 < cgraph->n_nodes; i++) {
        ggml_tensor * node = nodes[i];
        ggml_tensor * next = nodes[i + 1];
        const ggml_type t = gemv_type(node);
        if (t == GGML_TYPE_COUNT || (t == GGML_TYPE_Q4_0 && backend_ctx->kernel_mul_mat_q4_0_f32_sg16_multi == nullptr)) {
            continue;
        }
        if (next->op == GGML_OP_ADD && (next->src[0] == node || next->src[1] == node)) {
            params->add_alloc_dep(params->user_data, node->src[1], next);
        } else if (i + 2 < cgraph->n_nodes && same_input(node, next) && nodes[i + 2]->op == GGML_OP_GLU &&
                   reads(nodes[i + 2], node) && reads(nodes[i + 2], next)) {
            params->add_alloc_dep(params->user_data, node->src[1], nodes[i + 2]);
            i++;
        }
    }
}

static ggml_backend_i ggml_backend_opencl_i = {
    /* .get_name                = */ ggml_backend_opencl_name,
    /* .free                    = */ ggml_backend_opencl_free,
    /* .set_tensor_async        = */ ggml_backend_opencl_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_opencl_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,  /* ggml_backend_opencl_cpy_tensor_async */
    /* .synchronize             = */ ggml_backend_opencl_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_opencl_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ ggml_backend_opencl_graph_optimize,
};

ggml_backend_t ggml_backend_opencl_init(void) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_opencl_reg(), 0);
    ggml_backend_opencl_context *backend_ctx = ggml_cl_init(dev);
    backend_ctx->ref_count++;

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_opencl_guid(),
        /* .iface   = */ ggml_backend_opencl_i,
        /* .device  = */ dev,
        /* .context = */ backend_ctx
    };

    return backend;
}

bool ggml_backend_is_opencl(ggml_backend_t backend) {
    return backend && backend->iface.get_name == ggml_backend_opencl_name;
}

//
// buffer
//

static void ggml_backend_opencl_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
    delete ctx;
}

static void * ggml_backend_opencl_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer->buft->device->context;
    return (void *) (uintptr_t) dev_ctx->alignment;
}

static enum ggml_status ggml_backend_opencl_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;

    if (tensor->view_src != nullptr) {
        GGML_ASSERT(tensor->view_src->buffer->buft == buffer->buft);

        ggml_tensor_extra_cl * view_extra = (ggml_tensor_extra_cl *) tensor->view_src->extra;
        GGML_ASSERT(view_extra && "view_extra is nullptr?");

        // Reuse extra of the parent tensor. The offset of this view tensor
        // becomes `extra->offset + view_offs` and needs to be calculated when
        // it is used. This changes is needed because of the change to
        // ggml_alloc.c in https://github.com/ggml-org/llama.cpp/pull/7640.
        // `buffer` passed in here will always be `tensor->buffer`. It is OK
        // to allocate extras from the same buffer context for ordinary
        // intermediate tensors. But for views into kv cache tensors, doing so
        // would mess up the extras used by kv cache.
        // Before #7640, `buffer` is for intermediate tensors, which is always
        // different from that of kv cache tensors.
        //
        // NB: now extra->offset no longer accounts for view_offs.
        // NB: this should not apply to weight tensors (for end-to-end runs, but
        //     may apply for test-backend-ops).
        // FIXME: if any unexpected results are seen, double check the offset -
        // there could be other places that need fix.
        tensor->extra = view_extra;
    } else {
        {
            size_t offset = (char *) tensor->data - (char *) ggml_backend_opencl_buffer_get_base(buffer);

            ggml_tensor_extra_cl * extra = ctx->ggml_opencl_alloc_temp_tensor_extra();
            extra->offset = offset;
            extra->data_device = ctx->buffer[0];
            extra->actual_size = ggml_nbytes(tensor);

            tensor->extra = extra;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_opencl_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer->buft->device->context;
    ggml_backend_opencl_context * backend_ctx = dev_ctx->backend_ctx;

    cl_command_queue queue = backend_ctx->queue;

    ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
    // a 16-byte pattern fills faster than a 1-byte one on Mali; the rest, if any, byte by byte
    cl_uchar pattern[16];
    memset(pattern, value, sizeof(pattern));
    const size_t bulk = buffer->size / sizeof(pattern) * sizeof(pattern);
    for (cl_mem buf : ctx->buffer) {
        if (bulk > 0) {
            CL_CHECK(clEnqueueFillBuffer(queue, buf, pattern, sizeof(pattern), 0, bulk, 0, NULL, NULL));
        }
        if (bulk < buffer->size) {
            CL_CHECK(clEnqueueFillBuffer(queue, buf, &value, sizeof(value), bulk, buffer->size - bulk, 0, NULL, NULL));
        }
    }
    // submitted, not waited for: the transfers and kernels of this device go through the same in-order queue, so whatever
    // reads the buffer next comes after the fill (a cache that grows clears each new buffer, and the host would wait for
    // every one of them)
    CL_CHECK(clFlush(queue));
}

// a copy in this device's memory, for tensors in their plain layout (a cache that grows moves its rows to its new buffer with
// it, in place of a round trip through the host). Waited for, so that the caller can free the source at once.
static bool ggml_backend_opencl_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    const ggml_backend_buffer_t src_buf = src->view_src != nullptr ? src->view_src->buffer : src->buffer;
    if (src_buf == nullptr || src_buf->buft != buffer->buft || src->extra == nullptr || dst->extra == nullptr ||
        src->type != dst->type || !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || ggml_nbytes(src) != ggml_nbytes(dst)) {
        return false;
    }
    // weights may be in the layouts of their kernels; other quantized types are converted to those when they are set
    if (ggml_backend_buffer_get_usage(src_buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        ggml_backend_buffer_get_usage(buffer)  == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    switch (src->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_I32:
            break;
        case GGML_TYPE_Q8_0:
            if (ggml_cl_is_q8_0_soa(src) || ggml_cl_is_q8_0_soa(dst)) {
                return false;
            }
            break;
        case GGML_TYPE_Q4_0:
            if (ggml_cl_is_q4_0_soa(src) || ggml_cl_is_q4_0_soa(dst)) {
                return false;
            }
            break;
        default:
            return false;
    }
    const ggml_tensor_extra_cl * es = (const ggml_tensor_extra_cl *) src->extra;
    const ggml_tensor_extra_cl * ed = (const ggml_tensor_extra_cl *) dst->extra;
    const cl_ulong off_s  = es->offset + src->view_offs;
    const cl_ulong off_d  = ed->offset + dst->view_offs;
    const size_t nbytes = ggml_nbytes(src);
    // between two buffers only (the streams of one cache, in one buffer, keep the copy through the host)
    if (es->data_device == ed->data_device) {
        return false;
    }
    if (nbytes == 0) {
        return true;
    }
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer->buft->device->context;
    ggml_backend_opencl_context * backend_ctx = dev_ctx->backend_ctx;
    sync_with_other_backends(backend_ctx);
    // a kernel copies faster than clEnqueueCopyBuffer on Mali
    if (backend_ctx->kernel_cpy_u32_flat != nullptr && nbytes % 4 == 0 && off_s % 4 == 0 && off_d % 4 == 0) {
        cl_kernel k = backend_ctx->kernel_cpy_u32_flat;
        const cl_ulong ne = nbytes/4;
        const cl_ulong n4 = ne/4;
        CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem),   &es->data_device));
        CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_ulong), &off_s));
        CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_mem),   &ed->data_device));
        CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_ulong), &off_d));
        CL_CHECK(clSetKernelArg(k, 4, sizeof(cl_ulong), &ne));
        CL_CHECK(clSetKernelArg(k, 5, sizeof(cl_ulong), &n4));
        const size_t items = (size_t) n4 + (ne % 4 ? 1 : 0);
        const size_t lsz   = MIN((size_t) 64, backend_ctx->max_workgroup_size);
        size_t global_work_size[] = { (items + lsz - 1)/lsz*lsz, 1, 1 };
        size_t local_work_size[]  = { lsz, 1, 1 };
        CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, k, 1, NULL, global_work_size, local_work_size, 0, NULL, NULL));
    } else {
        CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, es->data_device, ed->data_device, off_s, off_d, nbytes, 0, NULL, NULL));
    }
    CL_CHECK(clFinish(backend_ctx->queue));
    return true;
}

static void ggml_backend_opencl_buffer_reset(ggml_backend_buffer_t buffer) {
    ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
    ctx->reset();
}

static ggml_backend_buffer_i ggml_backend_opencl_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_opencl_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_opencl_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_opencl_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_opencl_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_opencl_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_opencl_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_opencl_buffer_clear,
    /* .reset           = */ ggml_backend_opencl_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

//
// buffer type
//

const char * ggml_backend_opencl_buffer_type_get_name(ggml_backend_buffer_type_t buffer_type) {
    return "OpenCL";

    GGML_UNUSED(buffer_type);
}

static ggml_backend_buffer_t ggml_backend_opencl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buffer_type, size_t size) {
    ggml_backend_opencl_context *backend_ctx = ggml_cl_init(buffer_type->device);

    if (!backend_ctx->program_cache_initialized) {
        backend_ctx->program_cache = cl_program_cache_init(backend_ctx->device);
        backend_ctx->program_cache_initialized = true;
    }
    load_cl_kernels(backend_ctx);

    // clCreateBuffer returns -61 for size 0
    size = std::max(size, (size_t)1);

    cl_int err;
    cl_mem mem = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, size, NULL, &err);
    // On Adreno X1-85 the device pool intermittently fails at hundreds of MB
    // once the heap fragments (e.g. graph-allocator compute-buffer reserve
    // after model load). Four-step retry:
    //   1. normal alloc (fast path)
    //   2. clFinish + retry (drains in-flight allocs)
    //   3. cl_qcom_large_buffer (X2-class driver only, OpenCL 3.0 only)
    //   4. ALLOC_HOST_PTR (host-pinned pool) - last-resort fallback. This
    //      buffer backs compute scratch read/written by every kernel in the
    //      graph, so kernel accesses fall to host memory and runtime perf
    //      degrades meaningfully. Better than failing to load, but the user
    //      should see the warning and consider -ngl reduction.
    if (err != CL_SUCCESS) {
        clFinish(backend_ctx->queue);
        mem = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, size, NULL, &err);
    }
#if GGML_OPENCL_TARGET_VERSION >= 300
    // clCreateBufferWithProperties and cl_mem_properties are OpenCL 3.0. Drivers older than
    // that do not export the symbol, so a build targeting them fails to link. The large
    // buffer extension is only ever enabled on drivers that are well past 3.0, so this path
    // is dead there anyway.
    if (err != CL_SUCCESS && backend_ctx->adreno_use_large_buffer) {
        cl_mem_properties props[] = { 0x41A6 /* CL_LARGE_BUFFER_QCOM */, 1, 0 };
        mem = clCreateBufferWithProperties(backend_ctx->context, props, CL_MEM_READ_WRITE, size, NULL, &err);
    }
#endif
    if (err != CL_SUCCESS) {
        mem = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, size, NULL, &err);
        if (err == CL_SUCCESS) {
            GGML_LOG_WARN("%s: %.2f MiB allocated via CL_MEM_ALLOC_HOST_PTR fallback - "
                          "device pool exhausted; runtime perf will be degraded. "
                          "Consider lowering -ngl or context size.\n",
                          __func__, size / 1024.0 / 1024.0);
        }
    }

    if (err != CL_SUCCESS) {
        GGML_LOG_ERROR("%s: failed to allocate %.2f MiB (err=%d). "
                       "Consider reducing -ngl, lowering -c / -ub, or using quantized KV cache.\n",
                       __func__, size / 1024.0 / 1024.0, err);
        return nullptr;
    }

    ggml_backend_opencl_buffer_context * ctx = new ggml_backend_opencl_buffer_context(mem);

    return ggml_backend_buffer_init(buffer_type, ggml_backend_opencl_buffer_interface, ctx, size);
}

static size_t ggml_backend_opencl_buffer_type_get_alignment(ggml_backend_buffer_type_t buffer_type) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer_type->device->context;
    return dev_ctx->alignment;
}

static size_t ggml_backend_opencl_buffer_type_get_max_size(ggml_backend_buffer_type_t buffer_type) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer_type->device->context;
    return dev_ctx->max_alloc_size;
}

static bool ggml_backend_opencl_buffer_type_supports_backend(ggml_backend_buffer_type_t buft, ggml_backend_t backend) {
    return ggml_backend_is_opencl(backend);

    UNUSED(buft);
}

static size_t ggml_backend_opencl_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    size_t size = ggml_nbytes(tensor);
#ifdef GGML_OPENCL_SOA_Q
    // set_tensor carves quantized weights into per-component subbuffers (d/q,
    // ql/qh/s/d, ...) whose origins are each rounded up to the device base
    // alignment. When a component's size is not a multiple of the alignment
    // (e.g. q6_K [1536,49155]: size_s = 49155*96 leaves a 96-byte gap at 128-byte
    // alignment), the aligned carve extends past ggml_nbytes and the last
    // subbuffer would overlap the next tensor in the pool. Reserve the worst-case
    // carve slack: at most 5 components (q5_K), i.e. 4 aligned gaps.
    if (ggml_is_quantized(tensor->type)) {
        ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buft->device->context;
        size += 4 * dev_ctx->alignment;
    }
#endif // GGML_OPENCL_SOA_Q
    return size;
}

static ggml_backend_buffer_type_i ggml_backend_opencl_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_opencl_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_opencl_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_opencl_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_opencl_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_opencl_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

//
// host buffer type: memory the CPU and the kernels share on unified memory (ggml_cl_host_alloc)
//

static void ggml_backend_opencl_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_cl_host_alloc * a = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_cl_host_mutex);
        a = ggml_cl_host_find_locked(buffer->context);
        GGML_ASSERT(a != nullptr);
        g_cl_host_allocs.erase(std::find(g_cl_host_allocs.begin(), g_cl_host_allocs.end(), a));
        g_cl_host_count.store(g_cl_host_allocs.size(), std::memory_order_release);
    }
    if (a->mapped) {
        CL_CHECK(clEnqueueUnmapMemObject(a->queue, a->mem, a->base, 0, nullptr, nullptr));
    }
    CL_CHECK(clFinish(a->queue));
    CL_CHECK(clReleaseMemObject(a->mem));
    delete a;
}

static enum ggml_status ggml_backend_opencl_host_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src != nullptr) {
        tensor->extra = tensor->view_src->extra;
        return GGML_STATUS_SUCCESS;
    }
    ggml_cl_host_alloc * a = ggml_cl_host_find(buffer->context);
    GGML_ASSERT(a != nullptr);
    if (a->n_extras == a->extras.size()) {
        a->extras.push_back(std::make_unique<ggml_tensor_extra_cl>());
    }
    ggml_tensor_extra_cl * extra = a->extras[a->n_extras++].get();
    extra->data_device = a->mem;
    extra->offset      = (uint8_t *) tensor->data - a->base;
    extra->actual_size = ggml_nbytes(tensor);
    tensor->extra = extra;
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_opencl_host_buffer_reset(ggml_backend_buffer_t buffer) {
    ggml_cl_host_alloc * a = ggml_cl_host_find(buffer->context);
    GGML_ASSERT(a != nullptr);
    a->n_extras = 0;
}

const char * ggml_backend_opencl_host_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "OpenCL_Host";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_opencl_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_opencl_context * backend_ctx = ggml_cl_init(buft->device);
    size = std::max(size, (size_t) 1);

    // unlike CPU memory the buffer is committed when it is created (e.g. the whole cache of a long context): what does not fit in
    // the free memory stays in CPU memory, where the kernels do not read it in place
    size_t free  = 0;
    size_t total = 0;
    ggml_backend_dev_memory(buft->device, &free, &total);
    // the tensors hold CPU addresses while the buffer is unmapped and mapped again around every graph that uses it, but OpenCL ties
    // the address of a new mapping to the old one only for CL_MEM_USE_HOST_PTR buffers: each buffer is mapped twice here, and
    // once a driver has moved a mapping, the host buffers of the process stay in CPU memory
    static std::atomic<bool> map_moved { false };
    cl_int err = CL_OUT_OF_HOST_MEMORY;
    cl_mem mem = size <= free && !map_moved.load() ?
        clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, size, nullptr, &err) : nullptr;
    void * ptr = nullptr;
    if (err == CL_SUCCESS) {
        ptr = clEnqueueMapBuffer(backend_ctx->queue, mem, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, size, 0, nullptr, nullptr, &err);
        bool mapped = err == CL_SUCCESS;
        if (mapped && (uintptr_t) ptr % TENSOR_ALIGNMENT != 0) {
            err = CL_MAP_FAILURE;
        } else if (mapped) {
            CL_CHECK(clEnqueueUnmapMemObject(backend_ctx->queue, mem, ptr, 0, nullptr, nullptr));
            CL_CHECK(clFinish(backend_ctx->queue));
            void * again = clEnqueueMapBuffer(backend_ctx->queue, mem, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, size, 0, nullptr, nullptr, &err);
            mapped = err == CL_SUCCESS;
            if (mapped && again != ptr) {
                if (!map_moved.exchange(true)) {
                    GGML_LOG_WARN("%s: the driver mapped a host buffer again at another address, host buffers use CPU memory\n", __func__);
                }
                ptr = again;
                err = CL_MAP_FAILURE;
            }
        }
        if (err != CL_SUCCESS) {
            if (mapped) {
                CL_CHECK(clEnqueueUnmapMemObject(backend_ctx->queue, mem, ptr, 0, nullptr, nullptr));
                CL_CHECK(clFinish(backend_ctx->queue));
            }
            CL_CHECK(clReleaseMemObject(mem));
            err = CL_MAP_FAILURE;
        }
    }
    if (err != CL_SUCCESS && map_moved.load()) {
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }
    if (err != CL_SUCCESS) {
        GGML_LOG_WARN("%s: no %.2f MiB of host memory (err=%d, %.2f MiB free), using CPU memory\n", __func__, size / 1024.0 / 1024.0, err,
                      free / 1024.0 / 1024.0);
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_cl_host_alloc * a = new ggml_cl_host_alloc;
    a->mem    = mem;
    a->queue  = backend_ctx->queue;
    a->base   = (uint8_t *) ptr;
    a->size   = size;
    a->mapped = true;
    a->buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    a->buffer->buft = buft;
    a->buffer->iface.free_buffer = ggml_backend_opencl_host_buffer_free_buffer;
    a->buffer->iface.init_tensor = ggml_backend_opencl_host_buffer_init_tensor;
    a->buffer->iface.reset       = ggml_backend_opencl_host_buffer_reset;
    std::lock_guard<std::mutex> lock(g_cl_host_mutex);
    g_cl_host_allocs.push_back(a);
    g_cl_host_count.store(g_cl_host_allocs.size(), std::memory_order_release);
    return a->buffer;
}

static size_t ggml_backend_opencl_host_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    ggml_backend_opencl_context * backend_ctx = ggml_cl_init(buft->device);
    return std::max((size_t) backend_ctx->alignment, (size_t) TENSOR_ALIGNMENT);
}

static size_t ggml_backend_opencl_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    return ggml_cl_init(buft->device)->max_alloc_size;
}

static bool ggml_backend_opencl_host_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_opencl_host_buffer_type(ggml_backend_dev_t dev) {
    static ggml_backend_buffer_type buft = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_opencl_host_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_opencl_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ ggml_backend_opencl_host_buffer_type_get_alignment,
            /* .get_max_size     = */ ggml_backend_opencl_host_buffer_type_get_max_size,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ ggml_backend_opencl_host_buffer_type_is_host,
        },
        /* .device   = */ dev,
        /* .context  = */ nullptr,
    };
    return &buft;
}

//
// backend device
//

static const char * ggml_backend_opencl_device_get_name(ggml_backend_dev_t dev) {
    return "GPUOpenCL";

    GGML_UNUSED(dev);
}

static const char * ggml_backend_opencl_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_opencl_device_context *dev_ctx = (ggml_backend_opencl_device_context *) dev->context;
    return dev_ctx->device_name.c_str();
}

static void ggml_backend_opencl_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) dev->context;

    static const size_t opencl_extra_margin = 1024ull*1024ull*1024ull;

    // OpenCL does not provide reliable currently-free device memory.
    // Use total/global memory as a best-effort upper bound.
    // Improved safety: Reduce by a 1GiB extra margin for common --fit
    *total = dev_ctx->global_mem_size;
    *free  = *total > opencl_extra_margin ? *total - opencl_extra_margin : 0;

#if defined(__linux__)
    // integrated GPUs allocate from system RAM and report most of it as global memory, so cap free memory by MemAvailable
    if (dev_ctx->host_unified_memory) {
        if (FILE * f = fopen("/proc/meminfo", "r")) {
            char line[256];
            unsigned long long kb = 0;
            while (fgets(line, sizeof(line), f)) {
                if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                    const unsigned long long avail = kb * 1024;
                    *free = (size_t) std::min<unsigned long long>(*free, avail > opencl_extra_margin ? avail - opencl_extra_margin : 0);
                    break;
                }
            }
            fclose(f);
        }
    }
#endif
}

// GPUs on the generic kernels are integrated GPUs of phones and SoCs, where the CPU is often faster at generation: as integrated
// GPUs llama picks them by default only when no backend offers a GPU (and then from OpenCL rather than from Vulkan, which also
// offers them; see llama_igpu_from_opencl in src/llama.cpp)
static enum ggml_backend_dev_type ggml_backend_opencl_device_get_type(ggml_backend_dev_t dev) {
    const ggml_backend_opencl_device_context * dev_ctx = (const ggml_backend_opencl_device_context *) dev->context;
    return ggml_cl_sg16_family(dev_ctx->gpu_family) ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_opencl_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_opencl_device_get_name(dev);
    props->description = ggml_backend_opencl_device_get_description(dev);
    props->type        = ggml_backend_opencl_device_get_type(dev);
    ggml_backend_opencl_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = ggml_backend_dev_caps {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
        /* .fast_async_host_input = */ ggml_cl_vendor_params_for(((const ggml_backend_opencl_device_context *) dev->context)->gpu_family).async_input,
    };
}

// One-time check of the paths that run on GPUs we could not test: each runs on a small pseudo-random problem and is
// compared with a reference computed on the CPU. A path that fails to build, to run or to match is disabled.
static float ggml_cl_check_value(uint32_t i, uint32_t seed) {
    uint32_t x = i*2654435761u ^ seed*2246822519u;
    x ^= x >> 15;
    x *= 2654435761u;
    x ^= x >> 13;
    return (float)(x % 2001) / 1000.0f - 1.0f;
}

// quantizes check values; a type that needs an importance matrix gets a uniform one. The iq2 and iq3 types get pseudo-random
// blocks made from the values instead: quantizing to them first builds lookup maps of their grids, which takes seconds per
// process, and every bit pattern of their grid indices, signs and scales is a valid block (the reference dequantizes the
// same blocks).
static void ggml_cl_check_quantize(ggml_type type, const float * src, void * dst, int64_t nrows, int64_t n_per_row) {
    if (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS ||
        type == GGML_TYPE_IQ3_S) {
        const int64_t qk = ggml_blck_size(type);
        const size_t  bs = ggml_type_size(type); // the fp16 scale first, then indices, signs and scales
        GGML_ASSERT(bs <= (size_t) qk);
        for (int64_t b = 0; b < nrows*n_per_row/qk; b++) {
            const float * v   = src + b*qk;
            uint8_t     * blk = (uint8_t *) dst + b*bs;
            for (size_t j = 2; j < bs; j++) {
                uint32_t u;
                memcpy(&u, &v[j], sizeof(u));
                blk[j] = (uint8_t) ((u*2654435761u) >> 24);
            }
            // weights of about the size of the check values
            const ggml_fp16_t d = ggml_fp32_to_fp16(0.0005f + 0.02f*fabsf(v[0]));
            memcpy(blk, &d, sizeof(d));
        }
        return;
    }
    std::vector<float> imatrix;
    if (ggml_quantize_requires_imatrix(type)) {
        imatrix.assign(n_per_row, 1.0f);
    }
    ggml_quantize_chunk(type, src, dst, 0, nrows, n_per_row, imatrix.empty() ? nullptr : imatrix.data());
}

void ggml_cl_check_fill(ggml_tensor * t, uint32_t seed, float scale) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> f(n);
    for (int64_t i = 0; i < n; i++) {
        f[i] = ggml_cl_check_value((uint32_t)i, seed) * scale;
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(n);
        ggml_fp32_to_fp16_row(f.data(), h.data(), n);
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<uint8_t> q(ggml_nbytes(t));
        ggml_cl_check_quantize(t->type, f.data(), q.data(), ggml_nrows(t), t->ne[0]);
        ggml_backend_tensor_set(t, q.data(), 0, q.size());
    }
}

// the values a tensor holds on the device, as floats
std::vector<float> ggml_cl_check_get(const ggml_tensor * t) {
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> f(ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) {
        memcpy(f.data(), raw.data(), raw.size());
    } else {
        ggml_get_type_traits(t->type)->to_float(raw.data(), f.data(), ggml_nelements(t));
    }
    return f;
}

double ggml_cl_check_nmse(const std::vector<float> & x, const std::vector<double> & ref) {
    double e = 0.0;
    double r = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (!std::isfinite(x[i])) {
            return INFINITY;
        }
        e += (x[i] - ref[i])*(x[i] - ref[i]);
        r += ref[i]*ref[i];
    }
    return r > 0.0 ? e/r : e;
}

// n_mats matmuls of type x [K, M] weights with one [K, N] input; NMSE against the CPU, INFINITY on failure
// With ms: no check, the time of the path disable_f16_matmul selects (best of 3 rounds of 5 runs); with ms_other too, each
// round also times the other path on the same weights (filling them is slower than the matmuls for the iq types).
static double ggml_cl_check_mul_mat(ggml_backend_t backend, ggml_type type, int K, int M, int N, int n_mats, double * ms = nullptr,
                                    double * ms_other = nullptr) {
    ggml_init_params params = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * w[3];
    ggml_tensor * y[3];
    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int m = 0; m < n_mats; m++) {
        w[m] = ggml_new_tensor_2d(ctx, type, K, M);
        y[m] = ggml_mul_mat(ctx, w[m], x);
        ggml_build_forward_expand(gf, y[m]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    double result = INFINITY;
    if (buf) {
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_cl_check_fill(x, 1, 1.0f);
        for (int m = 0; m < n_mats; m++) {
            ggml_cl_check_fill(w[m], 2 + m, 0.05f);
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
            if (ms) {
                ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
                const bool f16_off = backend_ctx->disable_f16_matmul;
                auto time5 = [&]() {
                    const int64_t t0 = ggml_time_us();
                    for (int r = 0; r < 5; r++) {
                        ggml_backend_graph_compute(backend, gf);
                    }
                    return (ggml_time_us() - t0) / 5000.0;
                };
                *ms = INFINITY;
                bool other_ok = false;
                if (ms_other) {
                    *ms_other = INFINITY;
                    backend_ctx->disable_f16_matmul = !f16_off;
                    other_ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
                    backend_ctx->disable_f16_matmul = f16_off;
                }
                for (int round = 0; round < 3; round++) {
                    *ms = std::min(*ms, time5());
                    if (other_ok) {
                        backend_ctx->disable_f16_matmul = !f16_off;
                        *ms_other = std::min(*ms_other, time5());
                        backend_ctx->disable_f16_matmul = f16_off;
                    }
                }
            }
            // the reference uses the same quantized weights and the input as stored on the device
            const std::vector<float> xf = ggml_cl_check_get(x);
            result = 0.0;
            for (int m = 0; m < n_mats && !ms; m++) {
                std::vector<float> wf((size_t)K*M);
                std::vector<float> yf = ggml_cl_check_get(y[m]);
                std::vector<uint8_t> wq(ggml_nbytes(w[m]));
                std::vector<float> f((size_t)K*M);
                for (size_t i = 0; i < f.size(); i++) {
                    f[i] = ggml_cl_check_value((uint32_t)i, 2 + m) * 0.05f;
                }
                if (type == GGML_TYPE_F32) {
                    wf = f;
                } else {
                    ggml_cl_check_quantize(type, f.data(), wq.data(), M, K);
                    ggml_get_type_traits(type)->to_float(wq.data(), wf.data(), (int64_t)K*M);
                }
                std::vector<double> ref((size_t)M*N);
                for (int t = 0; t < N; t++) {
                    for (int o = 0; o < M; o++) {
                        double s = 0.0;
                        for (int k = 0; k < K; k++) {
                            s += (double)wf[(size_t)o*K + k] * xf[(size_t)t*K + k];
                        }
                        ref[(size_t)t*M + o] = s;
                    }
                }
                result = std::max(result, ggml_cl_check_nmse(yf, ref));
            }
        }
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    return result;
}

// a MUL_MAT_ID of [K, M, E] experts of type with T tokens of topk slots each and an input of ne11 rows per token (1: shared by
// the slots, as gate and up; topk: one per slot, as down); NMSE against the CPU, INFINITY on failure. The tokens pick their
// experts unevenly: some experts get several tiles of pairs, some none.
static double ggml_cl_check_mul_mat_id(ggml_backend_t backend, ggml_type type, int K, int M, int E, int topk, int T, int ne11) {
    ggml_init_params params = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * w   = ggml_new_tensor_3d(ctx, type, K, M, E);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, T);
    // the ids as llama.cpp makes them: the first topk of a row per expert (a view of the router's sort); the MoE paths that
    // sort the pairs by expert take the row stride for the number of experts and do not apply to other ids
    ggml_tensor * ids_all = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, E, T);
    ggml_tensor * ids = ggml_view_2d(ctx, ids_all, topk, T, ids_all->nb[1], 0);
    ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    double result = INFINITY;
    if (buf) {
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_cl_check_fill(x, 1, 1.0f);
        ggml_cl_check_fill(w, 2, 0.05f);
        // topk different experts per token (offsets k*(k+1)/2 from a start that favours a few experts), the rest of a row
        // valid ids that are not read
        std::vector<int32_t> id((size_t)E*T);
        for (int t = 0; t < T; t++) {
            for (int k = 0; k < E; k++) {
                id[(size_t)t*E + k] = k < topk ? (t*t + k*(k + 1)/2) % E : k;
            }
        }
        ggml_backend_tensor_set(ids_all, id.data(), 0, ggml_nbytes(ids_all));
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
            const std::vector<float> xf = ggml_cl_check_get(x);
            const std::vector<float> yf = ggml_cl_check_get(y);
            // the reference uses the same quantized weights
            std::vector<float>   f((size_t)K*M*E);
            std::vector<float>   wf((size_t)K*M*E);
            std::vector<uint8_t> wq(ggml_nbytes(w));
            for (size_t i = 0; i < f.size(); i++) {
                f[i] = ggml_cl_check_value((uint32_t)i, 2) * 0.05f;
            }
            ggml_cl_check_quantize(type, f.data(), wq.data(), (int64_t)M*E, K);
            ggml_get_type_traits(type)->to_float(wq.data(), wf.data(), (int64_t)K*M*E);
            std::vector<double> ref((size_t)M*topk*T);
            for (int t = 0; t < T; t++) {
                for (int k = 0; k < topk; k++) {
                    const int     e  = id[(size_t)t*E + k];
                    const float * xr = xf.data() + ((size_t)t*ne11 + k % ne11)*K;
                    for (int m = 0; m < M; m++) {
                        const float * wr = wf.data() + ((size_t)e*M + m)*K;
                        double s = 0.0;
                        for (int i = 0; i < K; i++) {
                            s += (double)wr[i]*xr[i];
                        }
                        ref[((size_t)t*topk + k)*M + m] = s;
                    }
                }
            }
            result = ggml_cl_check_nmse(yf, ref);
        }
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    return result;
}

// The fp16 matmul on a [K, M] weight of buffer type buft in host memory in a layout of the CPU backend, with a [K, N] input,
// next to the same weight in an OpenCL buffer: NMSE against the CPU, INFINITY on failure or, when the OpenCL layout also takes
// the fp16 matmul, if the two results differ in any bit; NAN if the weight does not end up in host memory in a layout read here.
static double ggml_cl_check_mul_mat_cpu(ggml_backend_t backend, ggml_type type, ggml_backend_buffer_type_t buft, int K, int M, int N) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_init_params params = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, type, K, M);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf_w) {
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    ggml_tensor * w_cl = ggml_new_tensor_2d(ctx, type, K, M);
    ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * y    = ggml_mul_mat(ctx, w, x);
    ggml_tensor * y_cl = ggml_mul_mat(ctx, w_cl, x);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_build_forward_expand(gf, y_cl);
    ggml_backend_buffer_t buf = buf_w ? ggml_backend_alloc_ctx_tensors(ctx, backend) : nullptr;
    double result = INFINITY;
    if (buf) {
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_cl_check_fill(w,    2, 0.05f);
        ggml_cl_check_fill(w_cl, 2, 0.05f);
        ggml_cl_check_fill(x,    1, 1.0f);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        if (!ggml_cl_f16_img_cpu_ok(backend_ctx, y)) {
            result = NAN;
        } else if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
            std::vector<float> f((size_t)K*M);
            for (size_t i = 0; i < f.size(); i++) {
                f[i] = ggml_cl_check_value((uint32_t)i, 2) * 0.05f;
            }
            std::vector<uint8_t> wq(ggml_row_size(type, K)*M);
            std::vector<float>   wf((size_t)K*M);
            ggml_cl_check_quantize(type, f.data(), wq.data(), M, K);
            ggml_get_type_traits(type)->to_float(wq.data(), wf.data(), (int64_t)K*M);
            const std::vector<float> xf = ggml_cl_check_get(x);
            const std::vector<float> yf = ggml_cl_check_get(y);
            std::vector<double> ref((size_t)M*N);
            for (int t = 0; t < N; t++) {
                for (int o = 0; o < M; o++) {
                    double sum = 0.0;
                    for (int k = 0; k < K; k++) {
                        sum += (double)wf[(size_t)o*K + k] * xf[(size_t)t*K + k];
                    }
                    ref[(size_t)t*M + o] = sum;
                }
            }
            result = ggml_cl_check_nmse(yf, ref);
            if (ggml_cl_f16_img_supported(backend_ctx, y_cl) && ggml_cl_check_get(y_cl) != yf) {
                GGML_LOG_WARN("ggml_opencl: fp16 matmul on %s weights in the CPU's layout differs from the OpenCL layout\n", ggml_type_name(type));
                result = INFINITY;
            }
        }
        ggml_backend_buffer_free(buf);
    }
    if (buf_w) {
        ggml_backend_buffer_free(buf_w);
    }
    ggml_free(ctx);
    return result;
}

// kq = k*q, softmax(scale*kq + mask), v*p with T query tokens; NMSE of the output against the CPU
static double ggml_cl_check_attention(ggml_backend_t backend, int T, bool softmax_only) {
    const int D = 64, n_kv = 64, n_head = 4, n_head_kv = 2;
    const float scale = 0.125f;
    ggml_init_params params = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, T, n_head);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, n_head_kv);
    ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_kv, D, n_head_kv);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, T);
    ggml_tensor * kq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_kv, T, n_head);
    ggml_tensor * out = nullptr;
    if (softmax_only) {
        out = ggml_soft_max_ext(ctx, kq, mask, scale, 0.0f);
    } else {
        out = ggml_mul_mat(ctx, v, ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), mask, scale, 0.0f));
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    double result = INFINITY;
    if (buf) {
        ggml_cl_check_fill(q, 11, 1.0f);
        ggml_cl_check_fill(k, 12, 1.0f);
        ggml_cl_check_fill(v, 13, 1.0f);
        ggml_cl_check_fill(kq, 14, 8.0f);
        std::vector<ggml_fp16_t> mh((size_t)n_kv*T);
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < n_kv; j++) {
                mh[(size_t)t*n_kv + j] = ggml_fp32_to_fp16(j % 7 == 3 ? -INFINITY : 0.0f);
            }
        }
        ggml_backend_tensor_set(mask, mh.data(), 0, ggml_nbytes(mask));
        if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
            const std::vector<float> qf = ggml_cl_check_get(q);
            const std::vector<float> kf = ggml_cl_check_get(k);
            const std::vector<float> vf = ggml_cl_check_get(v);
            const std::vector<float> sf = ggml_cl_check_get(kq);
            const std::vector<float> of = ggml_cl_check_get(out);
            std::vector<double> ref(ggml_nelements(out));
            std::vector<double> p(n_kv);
            for (int h = 0; h < n_head; h++) {
                const int hk = h / (n_head / n_head_kv);
                for (int t = 0; t < T; t++) {
                    double mx = -INFINITY;
                    for (int j = 0; j < n_kv; j++) {
                        double s = 0.0;
                        if (softmax_only) {
                            s = sf[((size_t)h*T + t)*n_kv + j];
                        } else {
                            for (int d = 0; d < D; d++) {
                                s += (double)kf[((size_t)hk*n_kv + j)*D + d] * qf[((size_t)h*T + t)*D + d];
                            }
                        }
                        p[j] = j % 7 == 3 ? -INFINITY : s*scale;
                        mx = std::max(mx, p[j]);
                    }
                    double sum = 0.0;
                    for (int j = 0; j < n_kv; j++) {
                        p[j] = std::exp(p[j] - mx);
                        sum += p[j];
                    }
                    for (int j = 0; j < n_kv; j++) {
                        p[j] /= sum;
                    }
                    if (softmax_only) {
                        for (int j = 0; j < n_kv; j++) {
                            ref[((size_t)h*T + t)*n_kv + j] = p[j];
                        }
                    } else {
                        for (int d = 0; d < D; d++) {
                            double s = 0.0;
                            for (int j = 0; j < n_kv; j++) {
                                s += vf[((size_t)hk*D + d)*n_kv + j] * p[j];
                            }
                            ref[((size_t)h*T + t)*D + d] = s;
                        }
                    }
                }
            }
            result = ggml_cl_check_nmse(of, ref);
        }
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    return result;
}

// the fp16 weight matmul against the kernels it replaces, timed once per device and weight type, cached
static void ggml_cl_choose_f16_matmul(ggml_backend_t backend, ggml_backend_opencl_context * backend_ctx) {
    static const ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K,
                                       GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                                       GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ2_XXS,
                                       GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S };
    if (getenv("GGML_OPENCL_FORCE_F16_MATMUL") != nullptr) {
        GGML_LOG_INFO("ggml_opencl: fp16 weight matmul forced on by GGML_OPENCL_FORCE_F16_MATMUL\n");
        return;
    }
    std::string path;
    if (!backend_ctx->program_cache.dir.empty()) {
        // per device, driver and build: another build may have other kernels or another rule
        char name[64];
        snprintf(name, sizeof(name), "/f16-matmul-%016zx.txt",
                 std::hash<std::string>{}(backend_ctx->program_cache.key_suffix + " " + ggml_commit()));
        path = backend_ctx->program_cache.dir + name;
        if (FILE * f = fopen(path.c_str(), "r")) {
            char tname[32];
            int  on = 0;
            int  n  = 0;
            while (fscanf(f, "%31s %d", tname, &on) == 2) {
                for (ggml_type t : types) {
                    if (strcmp(tname, ggml_type_name(t)) == 0) {
                        // a saved choice never turns on an fp16 matmul that failed the self-check of this process
                        backend_ctx->f16_matmul_type[t] = backend_ctx->f16_matmul_type[t] && on != 0;
                        n++;
                    }
                }
            }
            fclose(f);
            if (n == (int) (sizeof(types)/sizeof(types[0]))) {
                return;
            }
        }
    }

    // the fp16 matmul must not be less accurate than the path it replaces: its NMSE against the exact result on the
    // check problem may be at most twice the other path's (plus 1e-7 for paths that are both almost exact); a path that is
    // more accurate (it expands the weights to fp32) is replaced only by an fp16 matmul at least 1.5 times as fast whose
    // error is the one it has on every type (the inputs rounded to fp16)
    std::string log;
    for (ggml_type t : types) {
        if (!backend_ctx->f16_matmul_type[t]) {
            continue;
        }
        double ms_f16 = INFINITY;
        double ms_old = INFINITY;
        backend_ctx->disable_f16_matmul = false;
        if (!std::isfinite(ggml_cl_check_mul_mat(backend, t, 1024, 1024, 512, 1, &ms_f16, &ms_old))) {
            ms_f16 = INFINITY;
            ms_old = INFINITY;
        }
        backend_ctx->disable_f16_matmul = true;
        const double err_old = ggml_cl_check_mul_mat(backend, t, 256, 64, 40, 1);
        backend_ctx->disable_f16_matmul = false;
        const double err_f16 = ggml_cl_check_mul_mat(backend, t, 256, 64, 40, 1);
        const bool accurate = err_f16 <= 2.0*err_old + 1e-7;
        // a previous path that fails the tolerance of the self-check loses to an fp16 matmul that passes it, whatever the speed
        const bool old_ok = err_old < 1e-3;
        if (!old_ok) {
            GGML_LOG_WARN("ggml_opencl: the previous %s weight matmul fails its check on %s (nmse %.1e)\n", ggml_type_name(t),
                          backend_ctx->device_name.c_str(), err_old);
        }
        // the timing runs while the process may still be busy loading, so the previous path needs a clear margin
        const bool fp16_level = err_f16 < 1e-5;
        backend_ctx->f16_matmul_type[t] = (accurate && (ms_f16 < 1.1*ms_old || (!old_ok && err_f16 < 1e-3))) ||
                                          (fp16_level && 1.5*ms_f16 < ms_old);
        char line[160];
        snprintf(line, sizeof(line), " %s %.2f/%.2f ms nmse %.1e/%.1e -> %s", ggml_type_name(t), ms_f16, ms_old, err_f16, err_old,
                 backend_ctx->f16_matmul_type[t] ? "fp16" : "previous");
        log += line;
    }
    GGML_LOG_INFO("ggml_opencl: fp16 vs previous weight matmul (1024x1024 x 512 tokens; error on the check problem):%s\n", log.c_str());
    if (!path.empty()) {
        if (FILE * f = fopen(path.c_str(), "w")) {
            for (ggml_type t : types) {
                fprintf(f, "%s %d\n", ggml_type_name(t), backend_ctx->f16_matmul_type[t] ? 1 : 0);
            }
            fclose(f);
        }
    }
}

// the self-checks run once per device, from supports_op or backend creation on any thread: a thread that asks during them waits,
// and the thread running them gets the answers of the state so far
static std::recursive_mutex g_cl_self_check_mutex;


// what the generic self-checks cover: the kernels they test and the switches that decide which of them run, as loaded
static std::string ggml_cl_check_fingerprint(const ggml_backend_opencl_context * c) {
    const cl_kernel kernels[] = {
        c->kernel_mul_mat_q4_0_f32_8x_flat_multi, c->kernel_mul_mat_q4_0_f32_sg16_add_norm, c->kernel_mul_mm_f16_f32_mma,
        c->kernel_soft_max_4_wg, c->kernel_attn_decode, c->kernel_rms_norm_mul_rows, c->kernel_qk_norm_rope_f32,
        c->kernel_qkv_norm_rope_f32, c->kernel_set_rows_f16_vt, c->kernel_soft_max_4_wg_f16, c->kernel_mul_mm_f16_img,
        c->kernel_f16_dequant_q4_0, c->kernel_f16_dequant_q4_1, c->kernel_f16_dequant_q5_0, c->kernel_f16_dequant_q5_1,
        c->kernel_f16_dequant_q8_0, c->kernel_f16_dequant_q4_K, c->kernel_f16_dequant_q5_K, c->kernel_f16_dequant_q6_K,
        c->kernel_f16_dequant_iq4_xs, c->kernel_f16_dequant_q2_K, c->kernel_f16_dequant_q3_K, c->kernel_f16_dequant_iq3_xxs,
        c->kernel_f16_dequant_iq3_s, c->kernel_f16_dequant_iq4_nl, c->kernel_f16_dequant_iq2_xxs, c->kernel_f16_dequant_iq2_xs,
        c->kernel_f16_dequant_iq2_s, c->kernel_f16_dequant_ks_q4_K, c->kernel_f16_dequant_ks_q6_K,
        c->kernel_f16_dequant_ks_q5_K,
        c->kernel_mul_mv_q4_K_f32_flat_multi, c->kernel_mul_mv_q4_K_f32_flat_swiglu,
        c->kernel_mul_mv_q4_0_f32_ncol[0], c->kernel_mul_mv_q4_0_f32_ncol[1], c->kernel_mul_mv_q4_0_f32_ncol[2],
        c->kernel_mul_mv_q4_K_f32_ncol[0], c->kernel_mul_mv_q4_K_f32_ncol[1],
        c->kernel_mul_mv_q6_K_f32_ncol[0], c->kernel_mul_mv_q6_K_f32_ncol[1],
        c->kernel_mul_mm_f32_f32_small[0], c->kernel_mul_mm_f32_f32_small[1],
        c->kernel_mul_mv_id_q4_0_f32_ncol[0], c->kernel_mul_mv_id_q4_0_f32_ncol[1], c->kernel_mul_mv_id_q4_0_f32_ncol[2],
        c->kernel_mul_mv_id_q4_K_f32_ncol[0], c->kernel_mul_mv_id_q4_K_f32_ncol[1],
        c->kernel_mul_mv_id_q6_K_f32_ncol[0], c->kernel_mul_mv_id_q6_K_f32_ncol[1],
        c->kernel_quantize_q8_32, c->kernel_mul_mv_q4_0_q8_ncol[0], c->kernel_mul_mv_q4_0_q8_ncol[1],
        c->kernel_mul_mv_q4_K_q8_ncol[0], c->kernel_mul_mv_q4_K_q8_ncol[1],
        c->kernel_mul_mv_q5_K_q8_ncol[0], c->kernel_mul_mv_q5_K_q8_ncol[1], c->kernel_mul_mv_q6_K_q8_ncol[0],
        c->kernel_mul_mv_q6_K_q8_ncol[1], c->kernel_mul_mv_q8_0_q8_ncol[0], c->kernel_mul_mv_q8_0_q8_ncol[1],
    };
    const bool flags[] = {
        c->disable_fusion, c->disable_f16_matmul, c->fai_loaded, c->disable_gemv_norm, c->qk_norm_rope_rows,
        c->disable_attn_strided, ggml_cl_sg16_family(c->gpu_family),
    };
    std::string fp = "k";
    for (cl_kernel k : kernels) {
        fp += k != nullptr ? '1' : '0';
    }
    fp += " f";
    for (bool f : flags) {
        fp += f ? '1' : '0';
    }
    return fp;
}

// The file that records a pass of the generic self-checks with this device, driver, build and OpenCL settings, in the
// program cache directory; empty without one.
std::string ggml_cl_check_marker(const ggml_backend_opencl_context * backend_ctx) {
    if (backend_ctx->program_cache.dir.empty()) {
        return {};
    }
    std::string key = backend_ctx->program_cache.key_suffix + " " + ggml_commit() + " " __DATE__ " " __TIME__;
    std::vector<std::string> vars;
    for (char ** e = GGML_CL_ENVIRON; e != nullptr && *e != nullptr; e++) {
        if (strncmp(*e, "GGML_OPENCL_", 12) == 0) {
            vars.emplace_back(*e);
        }
    }
    std::sort(vars.begin(), vars.end());
    for (const std::string & v : vars) {
        key += "\n" + v;
    }
    char name[64];
    snprintf(name, sizeof(name), "/self-check-passed-%016zx", std::hash<std::string>{}(key));
    return backend_ctx->program_cache.dir + name;
}

// the fingerprint recorded in the marker, or an empty string
static std::string ggml_cl_check_marker_read(const std::string & path) {
    std::string fp;
    if (FILE * f = path.empty() ? nullptr : fopen(path.c_str(), "r")) {
        char line[256];
        if (fgets(line, sizeof(line), f) != nullptr) {
            fp = line;
            while (!fp.empty() && (fp.back() == '\n' || fp.back() == '\r')) {
                fp.pop_back();
            }
        }
        fclose(f);
    }
    return fp;
}

static void ggml_cl_self_check(ggml_backend_t backend) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    std::lock_guard<std::recursive_mutex> lock(g_cl_self_check_mutex);
    if (backend_ctx->self_checked || backend_ctx->self_check_running) {
        return;
    }
    backend_ctx->self_check_running = true;
    // the kernels are otherwise loaded with the first buffer
    if (!backend_ctx->program_cache_initialized) {
        backend_ctx->program_cache = cl_program_cache_init(backend_ctx->device);
        backend_ctx->program_cache_initialized = true;
    }
    load_cl_kernels(backend_ctx);
    const int64_t t0 = ggml_time_us();
    const char * dev = backend_ctx->device_name.c_str();
    const double tol = 1e-3;

    // every check passed with this device, driver, build, settings and kernel set before: the paths stay as passing checks
    // leave them
    const std::string marker = ggml_cl_check_marker(backend_ctx);
    const std::string fingerprint = ggml_cl_check_fingerprint(backend_ctx);
    if (!marker.empty() && ggml_cl_check_marker_read(marker) == fingerprint) {
        if (backend_ctx->kernel_mul_mm_f16_img != nullptr && !backend_ctx->disable_f16_matmul) {
            ggml_cl_choose_f16_matmul(backend, backend_ctx);
        }
        backend_ctx->fai_ok    = backend_ctx->fai_loaded;
        backend_ctx->fai_q8_ok = backend_ctx->fai_loaded;
        backend_ctx->fai_q4_ok = backend_ctx->fai_loaded;
        GGML_LOG_INFO("ggml_opencl: self-checks passed before with this device, driver, build and kernels, not run again (%.1f ms)\n",
                      (ggml_time_us() - t0)/1000.0);
        backend_ctx->self_check_running = false;
        backend_ctx->self_checked = true;
        return;
    }
    const int failures0 = backend_ctx->self_check_failures;

    // the 16-wide kernel variants, which were written for Intel GPUs: a single-token q4_0 matmul, on Mali too, since Arm lists
    // shader compiler defects for driver versions still in use (errata SDEN-3735689)
    if (ggml_cl_sg16_family(backend_ctx->gpu_family)) {
        const bool fused = backend_ctx->disable_fusion;
        backend_ctx->disable_fusion = true;
        if (!(ggml_cl_check_mul_mat(backend, GGML_TYPE_Q4_0, 256, 64, 1, 1) < tol)) {
            GGML_CL_FAIL("ggml_opencl: self-check of the 16-wide kernels failed on %s, the OpenCL backend takes no operations\n", dev);
            backend_ctx->self_check_failed = true;
        }
        backend_ctx->disable_fusion = fused;
    }

    if (backend_ctx->kernel_mul_mat_q4_0_f32_8x_flat_multi != nullptr && !backend_ctx->disable_fusion &&
        !(ggml_cl_check_mul_mat(backend, GGML_TYPE_Q4_0, 256, 64, 1, 3) < tol)) {
        GGML_CL_FAIL("ggml_opencl: batched single-token q4_0 matmul failed its self-check on %s, disabled\n", dev);
        backend_ctx->kernel_mul_mat_q4_0_f32_8x_flat_multi = nullptr;
    }
    if (backend_ctx->kernel_mul_mv_q4_K_f32_flat_multi != nullptr && !backend_ctx->disable_fusion &&
        !(ggml_cl_check_mul_mat(backend, GGML_TYPE_Q4_K, 256, 64, 1, 3) < tol)) {
        GGML_CL_FAIL("ggml_opencl: batched single-token q4_K matmul failed its self-check on %s, disabled\n", dev);
        backend_ctx->kernel_mul_mv_q4_K_f32_flat_multi  = nullptr;
        backend_ctx->kernel_mul_mv_q4_K_f32_flat_swiglu = nullptr;
    }
    // the few-token kernels: 2 tokens, 5 (3 per work-group, the last one partial), 7 (q4_0: 4 per work-group); in fp32, the
    // 8-bit ones (below) off
    const bool q8_ncol_off = backend_ctx->disable_q8_ncol;
    backend_ctx->disable_q8_ncol = true;
    for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        cl_kernel * ks = t == GGML_TYPE_Q4_0 ? backend_ctx->kernel_mul_mv_q4_0_f32_ncol :
                         t == GGML_TYPE_Q4_K ? backend_ctx->kernel_mul_mv_q4_K_f32_ncol : backend_ctx->kernel_mul_mv_q6_K_f32_ncol;
        if (ks[0] == nullptr && ks[1] == nullptr && ks[2] == nullptr) {
            continue;
        }
        for (int n : { 2, 5, 7 }) {
            if (!(ggml_cl_check_mul_mat(backend, t, 256, 64, n, 1) < tol)) {
                GGML_CL_FAIL("ggml_opencl: few-token %s matmul failed its self-check on %s, disabled\n", ggml_type_name(t), dev);
                for (int c = 0; c < 3; c++) {
                    if (ks[c] != nullptr) {
                        CL_CHECK(clReleaseKernel(ks[c]));
                        ks[c] = nullptr;
                    }
                }
                break;
            }
        }
    }
    backend_ctx->disable_q8_ncol = q8_ncol_off;
    // the 8-bit few-token kernels: 2 tokens (2 per work-group, also on 3 super-blocks or 17 blocks per row), 3 and 5 (4 per
    // work-group, the last one partial), 8, 39 (past the fp32 few-token kernels); on 1, 2 and 3 super-blocks per row (the two
    // halves of a subgroup take alternate super-blocks), q4_0 and q8_0 on 3 and 17 blocks of 32 per row (lanes without a
    // block, a lane with two)
    for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
        cl_kernel * ks = t == GGML_TYPE_Q4_0 ? backend_ctx->kernel_mul_mv_q4_0_q8_ncol :
                         t == GGML_TYPE_Q4_K ? backend_ctx->kernel_mul_mv_q4_K_q8_ncol :
                         t == GGML_TYPE_Q5_K ? backend_ctx->kernel_mul_mv_q5_K_q8_ncol :
                         t == GGML_TYPE_Q6_K ? backend_ctx->kernel_mul_mv_q6_K_q8_ncol : backend_ctx->kernel_mul_mv_q8_0_q8_ncol;
        if (q8_ncol_off || backend_ctx->kernel_quantize_q8_32 == nullptr || (ks[0] == nullptr && ks[1] == nullptr)) {
            continue;
        }
        static const int cases_k[][2] = { { 256, 2 }, { 768, 2 }, { 512, 3 }, { 768, 5 }, { 512, 8 }, { 256, 39 } };
        static const int cases_0[][2] = { { 96, 2 }, { 544, 2 }, { 544, 3 }, { 256, 5 }, { 512, 8 }, { 256, 39 } };
        for (const auto & c : t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0 ? cases_0 : cases_k) {
            if (!(ggml_cl_check_mul_mat(backend, t, c[0], 64, c[1], 1) < tol)) {
                GGML_CL_FAIL("ggml_opencl: 8-bit few-token %s matmul failed its self-check on %s, disabled\n", ggml_type_name(t), dev);
                for (int i = 0; i < 2; i++) {
                    if (ks[i] != nullptr) {
                        CL_CHECK(clReleaseKernel(ks[i]));
                        ks[i] = nullptr;
                    }
                }
                break;
            }
        }
    }
    // the small f32 matmul: 3 tokens (2 x 2 tiles, the last one partial), 22 (4 x 4 tiles, the last one partial)
    if (backend_ctx->kernel_mul_mm_f32_f32_small[0] != nullptr && backend_ctx->kernel_mul_mm_f32_f32_small[1] != nullptr &&
        (!(ggml_cl_check_mul_mat(backend, GGML_TYPE_F32, 1024, 62, 3, 1) < tol) ||
         !(ggml_cl_check_mul_mat(backend, GGML_TYPE_F32, 1024, 62, 22, 1) < tol))) {
        GGML_CL_FAIL("ggml_opencl: small f32 matmul failed its self-check on %s, disabled\n", dev);
        for (cl_kernel & k : backend_ctx->kernel_mul_mm_f32_f32_small) {
            CL_CHECK(clReleaseKernel(k));
            k = nullptr;
        }
    }
    // the few-token MUL_MAT_ID: 8 experts, 2 slots; 8 tokens (2 pairs per expert on average: 2 per work-group), 13 with one input
    // per slot (3), 60 (q4_0: 4, the others 3; experts with two tiles)
    for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        cl_kernel * ks = t == GGML_TYPE_Q4_0 ? backend_ctx->kernel_mul_mv_id_q4_0_f32_ncol :
                         t == GGML_TYPE_Q4_K ? backend_ctx->kernel_mul_mv_id_q4_K_f32_ncol : backend_ctx->kernel_mul_mv_id_q6_K_f32_ncol;
        const int n_ks = t == GGML_TYPE_Q4_0 ? 3 : 2;
        bool all = true;
        for (int c = 0; c < n_ks; c++) {
            all = all && ks[c] != nullptr;
        }
        if (all && (!(ggml_cl_check_mul_mat_id(backend, t, 256, 64, 8, 2,  8, 1) < tol) ||
                    !(ggml_cl_check_mul_mat_id(backend, t, 256, 64, 8, 2, 13, 2) < tol) ||
                    !(ggml_cl_check_mul_mat_id(backend, t, 256, 64, 8, 2, 60, 1) < tol))) {
            GGML_CL_FAIL("ggml_opencl: few-token %s MUL_MAT_ID failed its self-check on %s, disabled\n", ggml_type_name(t), dev);
            all = false;
        }
        if (!all) {
            for (int c = 0; c < n_ks; c++) {
                if (ks[c] != nullptr) {
                    CL_CHECK(clReleaseKernel(ks[c]));
                    ks[c] = nullptr;
                }
            }
        }
    }
    if (backend_ctx->kernel_attn_decode != nullptr && !backend_ctx->disable_fusion &&
        !(ggml_cl_check_attention(backend, 1, false) < tol)) {
        GGML_CL_FAIL("ggml_opencl: fused single-token attention failed its self-check on %s, disabled\n", dev);
        backend_ctx->kernel_attn_decode = nullptr;
    }
    if (backend_ctx->kernel_soft_max_4_wg != nullptr && !(ggml_cl_check_attention(backend, 8, true) < tol)) {
        GGML_CL_FAIL("ggml_opencl: work-group soft_max failed its self-check on %s, disabled\n", dev);
        backend_ctx->kernel_soft_max_4_wg = nullptr;
    }
    ggml_cl_self_check_attn(backend);
    if (backend_ctx->kernel_mul_mm_f16_img != nullptr && !backend_ctx->disable_f16_matmul) {
        static const ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K,
                                       GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                                       GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ2_XXS,
                                       GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S };
        for (ggml_type t : types) {
            // two matmuls on one input cover the single and the shared-input GEMM
            if (!(ggml_cl_check_mul_mat(backend, t, 256, 64, 40, 2) < tol)) {
                GGML_CL_FAIL("ggml_opencl: fp16 weight matmul failed its self-check for %s on %s, disabled for it\n", ggml_type_name(t), dev);
                backend_ctx->f16_matmul_type[t] = false;
            }
        }
        ggml_cl_choose_f16_matmul(backend, backend_ctx);
    }
    ggml_cl_self_check_fa(backend);
    GGML_LOG_INFO("ggml_opencl: self-check of the generic paths took %.1f ms\n", (ggml_time_us() - t0)/1000.0);
    if (!marker.empty() && backend_ctx->self_check_failures == failures0 && !backend_ctx->self_check_failed &&
        g_cl_program_build_failures == 0 && ggml_cl_check_fingerprint(backend_ctx) == fingerprint) {
        if (FILE * f = fopen(marker.c_str(), "w")) {
            fprintf(f, "%s\n", fingerprint.c_str());
            fclose(f);
        }
    }
    backend_ctx->self_check_running = false;
    backend_ctx->self_checked = true;
}

// The fp16 matmul on weights in the CPU's layouts in host memory, checked once the CPU has repacked weights into it (a model
// with no layer on the GPU); until then, and for a type that fails, those weights stay on the CPU.
static void ggml_cl_self_check_cpu_layouts(ggml_backend_t backend) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    std::lock_guard<std::recursive_mutex> lock(g_cl_self_check_mutex);
    if (backend_ctx->cpu_layouts_checked || !ggml_backend_opencl_device_borrows_buft(backend->device, nullptr)) {
        return;
    }
    backend_ctx->cpu_layouts_checked = true;
    if (backend_ctx->kernel_mul_mm_f16_img == nullptr || backend_ctx->disable_f16_matmul || backend_ctx->self_check_failed) {
        return;
    }
    // the CPU repacks into host memory only while a model loads, so the test weights are put there on this thread for the check
    const ggml_cl_cpu_repack_api & cpu = ggml_cl_cpu_repack();
    static const ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K,
                                       GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                                       GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ2_XXS,
                                       GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S };
    for (ggml_type t : types) {
        backend_ctx->f16_cpu_type[t] = true;
        const bool repack = t != GGML_TYPE_Q4_1 && t != GGML_TYPE_Q5_0 && t != GGML_TYPE_Q5_1 && t != GGML_TYPE_IQ4_XS &&
                            t != GGML_TYPE_Q2_K && t != GGML_TYPE_Q3_K && t != GGML_TYPE_IQ3_XXS && t != GGML_TYPE_IQ3_S &&
                            t != GGML_TYPE_IQ2_XXS && t != GGML_TYPE_IQ2_XS && t != GGML_TYPE_IQ2_S;
        ggml_backend_buffer_type_t buft = repack ? cpu.buft : ggml_backend_opencl_host_buffer_type(backend->device);
        if (repack && cpu.set_host_buft) {
            cpu.set_host_buft(ggml_backend_opencl_host_buffer_type(backend->device));
        }
        const double err = ggml_cl_check_mul_mat_cpu(backend, t, buft, 256, 64, 40);
        if (repack && cpu.set_host_buft) {
            cpu.set_host_buft(nullptr);
        }
        backend_ctx->f16_cpu_type[t] = err < 1e-3;
        if (!std::isnan(err) && !(err < 1e-3)) {
            GGML_LOG_WARN("ggml_opencl: fp16 matmul on %s weights in the CPU's layout failed its self-check on %s, they stay on the CPU\n",
                          ggml_type_name(t), backend_ctx->device_name.c_str());
        }
    }
}

static ggml_backend_t ggml_backend_opencl_device_init(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_opencl_context * backend_ctx = ggml_cl_init(dev);
    // Getting a new reference to the backend, increase ref_count
    backend_ctx->ref_count++;

    ggml_backend_t backend = new ggml_backend {
        /* .guid      = */ ggml_backend_opencl_guid(),
        /* .interface = */ ggml_backend_opencl_i,
        /* .device    = */ dev,
        /* .context   = */ backend_ctx,
    };

    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) dev->context;
    ggml_opencl_print_backend_info(dev_ctx);
    ggml_cl_self_check(backend);
    ggml_cl_self_check_cpu_layouts(backend);
    return backend;

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_opencl_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto * dev_ctx = static_cast<ggml_backend_opencl_device_context *>(dev->context);

    dev_ctx->buffer_type = ggml_backend_buffer_type{
        /* .iface   = */ ggml_backend_opencl_buffer_type_interface,
        /* .device  = */ dev,
        /* .context = */ nullptr,
    };

    return &dev_ctx->buffer_type;
}

static ggml_backend_buffer_t ggml_backend_opencl_device_buffer_from_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(ptr);
    GGML_UNUSED(size);
    GGML_UNUSED(max_tensor_size);
    return nullptr;
}

// the host buffer type is offered by the first device only
static bool ggml_cl_host_buffer_dev(ggml_backend_dev_t dev) {
    return !g_ggml_backend_opencl_devices.empty() && dev == &g_ggml_backend_opencl_devices[0] && ggml_cl_init(dev)->host_buffer &&
           ggml_cl_cpu_repack().buft != nullptr;
}

static ggml_backend_buffer_type_t ggml_backend_opencl_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    return ggml_cl_host_buffer_dev(dev) ? ggml_backend_opencl_host_buffer_type(dev) : nullptr;
}

static bool ggml_backend_opencl_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    ggml_backend_opencl_context * backend_ctx = ggml_cl_init(dev);
    // the model loader asks before any backend exists, and a failed self-check means no operations: run it first, so that
    // weights are not placed on a device that will take none of their operations
    if (!backend_ctx->self_checked) {
        ggml_backend backend { ggml_backend_opencl_guid(), ggml_backend_opencl_i, dev, backend_ctx };
        ggml_cl_self_check(&backend);
    }
    if (backend_ctx->host_buffer) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const ggml_tensor * src = op->src[i];
            const ggml_backend_buffer_t buffer = src ? (src->view_src ? src->view_src->buffer : src->buffer) : nullptr;
            if (buffer == nullptr) {
                continue;
            }
            // the CPU's repacked weights are read only by the fp16 matmul, and only in host memory (a repacked buffer that did not
            // fit there is in CPU memory)
            if (buffer->buft == ggml_cl_cpu_repack().buft) {
                const bool ok = op->op == GGML_OP_MUL_MAT_ID ? ggml_cl_moe_img_ok(backend_ctx, op) :
                                op->op == GGML_OP_MUL_MAT    ? ggml_cl_f16_img_cpu_ok(backend_ctx, op) : false;
                return i == 0 && ok && (src->data == nullptr || ggml_cl_host_alloc_of(src) != nullptr);
            }
            // quantized weights in the host buffer type keep the plain blocks, which only the fp16 matmul reads, and only for
            // types the CPU does not repack (the loader then gives those to the CPU repack)
            if (ggml_cl_host_weight(src)) {
                if (i != 0 || (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) ||
                    (ggml_cl_cpu_repack().supports && ggml_cl_cpu_repack().supports(src))) {
                    return false;
                }
                // while the model loads (no data yet), whether the kernels exist and passed the self-check decides
                if (src->data == nullptr) {
                    // q5_0 / q5_1 (the fallbacks of q4_K / q5_K for rows not a multiple of 256 wide), iq4_xs and the 2- and
                    // 3-bit types (k-quants, iq2, iq3) for dense matmuls only
                    const bool q5 = (src->type == GGML_TYPE_Q5_0 && backend_ctx->kernel_f16_dequant_cpu_q5_0 != nullptr) ||
                                    (src->type == GGML_TYPE_Q5_1 && backend_ctx->kernel_f16_dequant_cpu_q5_1 != nullptr) ||
                                    (src->type == GGML_TYPE_IQ4_XS && backend_ctx->kernel_f16_dequant_cpu_iq4_xs != nullptr) ||
                                    (src->type == GGML_TYPE_Q2_K && backend_ctx->kernel_f16_dequant_cpu_q2_K != nullptr) ||
                                    (src->type == GGML_TYPE_Q3_K && backend_ctx->kernel_f16_dequant_cpu_q3_K != nullptr) ||
                                    (src->type == GGML_TYPE_IQ3_XXS && backend_ctx->kernel_f16_dequant_cpu_iq3_xxs != nullptr) ||
                                    (src->type == GGML_TYPE_IQ3_S && backend_ctx->kernel_f16_dequant_cpu_iq3_s != nullptr) ||
                                    (src->type == GGML_TYPE_IQ2_XXS && backend_ctx->kernel_f16_dequant_cpu_iq2_xxs != nullptr) ||
                                    (src->type == GGML_TYPE_IQ2_XS && backend_ctx->kernel_f16_dequant_cpu_iq2_xs != nullptr) ||
                                    (src->type == GGML_TYPE_IQ2_S && backend_ctx->kernel_f16_dequant_cpu_iq2_s != nullptr);
                    return (src->type == GGML_TYPE_Q4_1 || (q5 && op->op == GGML_OP_MUL_MAT)) &&
                           !backend_ctx->disable_f16_matmul && !backend_ctx->self_check_failed &&
                           backend_ctx->kernel_mul_mm_f16_img != nullptr &&
                           (op->op == GGML_OP_MUL_MAT || (backend_ctx->kernel_mul_mm_f16_img_moe != nullptr &&
                                                          backend_ctx->kernel_f16_act_to_image_moe != nullptr &&
                                                          ggml_cl_sg16_family(backend_ctx->gpu_family))) &&
                           ggml_cl_vendor_params_for(backend_ctx->gpu_family).f16_img_gemm;
                }
                return op->op == GGML_OP_MUL_MAT_ID ? ggml_cl_moe_img_ok(backend_ctx, op) : ggml_cl_f16_img_cpu_ok(backend_ctx, op);
            }
        }
    }
    return ggml_opencl_supports_op(dev, op);
}

// a prompt matmul on weights in host memory in the CPU's layouts is worth running here: the GPU then takes the whole layer chain
static bool ggml_backend_opencl_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (!ggml_cl_host_buffer_dev(dev) || (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }
    // a small float weight in the host buffer type (a MoE router, the weights of a small float model), which the device reads in
    // place: offloading its matmul keeps the layer chain here
    const ggml_tensor * w  = op->src[0];
    const ggml_backend_buffer_t wbuf = w->view_src ? w->view_src->buffer : w->buffer;
    const bool host_float = op->op == GGML_OP_MUL_MAT && (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16) &&
        ggml_n_dims(w) == 2 && ggml_nbytes(w) <= (8u << 20) && wbuf != nullptr &&
        wbuf->buft->iface.get_name == ggml_backend_opencl_host_buffer_type_get_name;
    if (!host_float && !ggml_cl_cpu_layout(w)) {
        return false;
    }
    // measured on Mali-G715 with Qwen3-0.6B Q4_0: the layer chain on the GPU is 2.7x slower than the CPU at 32 tokens and as fast at 128
    static const int min_batch = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 128;
    ggml_backend_opencl_context * backend_ctx = ggml_cl_init(dev);
    // no lower limit on the size of the weight: a layer runs here as a chain, and a matmul that stayed on the CPU would cut it
    // the tokens of a MUL_MAT_ID are its third dimension
    const int64_t n_tokens = op->op == GGML_OP_MUL_MAT_ID ? op->src[1]->ne[2] : op->src[1]->ne[1];
    const bool    ok       = op->op == GGML_OP_MUL_MAT_ID ? ggml_cl_moe_img_ok(backend_ctx, op) :
                             host_float                   ? true : ggml_cl_f16_img_cpu_ok(backend_ctx, op);
    if (n_tokens < min_batch || !ok ||
        (op->src[0]->data != nullptr && ggml_cl_host_alloc_of(op->src[0]) == nullptr)) {
        return false;
    }
    backend_ctx->host_offloaded = true;
    return true;
}

// the device reads the host buffer type and the CPU's repacked weights in host memory in place, while the ops on them
// stay on the CPU unless offloaded; buft nullptr: whether some repacked weights are in host memory
bool ggml_backend_opencl_device_borrows_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (!ggml_cl_host_buffer_dev(dev)) {
        return false;
    }
    if (buft == nullptr) {
        // the CPU's repacked weights, and the weights of the host buffer type once a matmul on them runs here (a float model)
        const bool                       host_read = ggml_cl_init(dev)->host_offloaded;
        const ggml_backend_buffer_type_t host_buft = ggml_backend_opencl_host_buffer_type(dev);
        std::lock_guard<std::mutex> lock(g_cl_host_mutex);
        for (const ggml_cl_host_alloc * a : g_cl_host_allocs) {
            if (a->buffer->buft == ggml_cl_cpu_repack().buft ||
                (host_read && a->buffer->buft == host_buft && a->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
                return true;
            }
        }
        return false;
    }
    return buft == ggml_backend_opencl_host_buffer_type(dev) || buft == ggml_cl_cpu_repack().buft;
}

static bool ggml_backend_opencl_device_borrows_host_alloc(ggml_backend_dev_t dev) {
    return ggml_cl_host_buffer_dev(dev);
}

static bool ggml_backend_opencl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    // the host buffer type is read in place once matmuls on the CPU's weights run here, before that its tensors are copied as before
    if (ggml_cl_host_buffer_dev(dev) && (buft == ggml_cl_cpu_repack().buft ||
        (buft == ggml_backend_opencl_host_buffer_type(dev) && ggml_cl_init(dev)->host_offloaded))) {
        return true;
    }

    // Check 'dev' and 'buffer_type' are not objects belonging to this backend.
    if (dev->iface.get_name != ggml_backend_opencl_device_get_name ||
        buft->iface.get_name != ggml_backend_opencl_buffer_type_get_name) {
        return false;
    }

    // Check cl_context is the same. clEnqueue* commands may not use
    // buffers from another cl_context.
    ggml_backend_opencl_context * backend_ctx0 = ggml_cl_init(dev);
    ggml_backend_opencl_context * backend_ctx1 = ggml_cl_init(buft->device);
    return backend_ctx0->context == backend_ctx1->context;
}

struct ggml_backend_device_i ggml_backend_opencl_device_i = {
    /* .get_name             = */ ggml_backend_opencl_device_get_name,
    /* .get_description      = */ ggml_backend_opencl_device_get_description,
    /* .get_memory           = */ ggml_backend_opencl_device_get_memory,
    /* .get_type             = */ ggml_backend_opencl_device_get_type,
    /* .get_props            = */ ggml_backend_opencl_device_get_props,
    /* .init_backend         = */ ggml_backend_opencl_device_init,
    /* .get_buffer_type      = */ ggml_backend_opencl_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_opencl_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ ggml_backend_opencl_device_buffer_from_ptr,
    /* .supports_op          = */ ggml_backend_opencl_device_supports_op,
    /* .supports_buft        = */ ggml_backend_opencl_device_supports_buft,
    /* .offload_op           = */ ggml_backend_opencl_device_offload_op,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// Backend registry

static const char * ggml_backend_opencl_reg_get_name(ggml_backend_reg_t reg) {
    return "OpenCL";

    GGML_UNUSED(reg);
}

static size_t ggml_backend_opencl_reg_device_count(ggml_backend_reg_t reg) {
    return g_ggml_backend_opencl_devices.size();

    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_opencl_reg_device_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index < ggml_backend_opencl_reg_device_count(reg));

    return &g_ggml_backend_opencl_devices[index];

    GGML_UNUSED(reg);
    GGML_UNUSED(index);
}

static void * ggml_backend_opencl_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "ggml_backend_dev_borrows_buft") == 0) {
        return (void *) (ggml_backend_dev_borrows_buft_t) ggml_backend_opencl_device_borrows_buft;
    }
    if (strcmp(name, "ggml_backend_dev_borrows_host_alloc") == 0) {
        return (void *) (ggml_backend_dev_borrows_host_alloc_t) ggml_backend_opencl_device_borrows_host_alloc;
    }
    if (strcmp(name, "ggml_backend_set_cpu_reg") == 0) {
        return (void *) (ggml_backend_set_cpu_reg_t) ggml_backend_opencl_set_cpu_reg;
    }
    return nullptr;

    GGML_UNUSED(reg);
}

static struct ggml_backend_reg_i ggml_backend_opencl_reg_i = {
    /* .get_name         = */ ggml_backend_opencl_reg_get_name,
    /* .device_count     = */ ggml_backend_opencl_reg_device_count,
    /* .device_get       = */ ggml_backend_opencl_reg_device_get,
    /* .get_proc_address = */ ggml_backend_opencl_reg_get_proc_address,
};

ggml_backend_reg_t ggml_backend_opencl_reg(void) {
    static std::mutex mutex;
    static ggml_backend_reg reg;
    static bool initialized = false;
    std::lock_guard<std::mutex> lock(mutex);

    if (initialized) {
        return &reg;
    }
    initialized = true;

    g_ggml_backend_opencl_devices = ggml_opencl_probe_devices(&reg);

    reg = ggml_backend_reg{
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_opencl_reg_i,
        /* .context     = */ NULL,
    };

    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_opencl_reg)

#ifdef GGML_OPENCL_VARIANT
// A plugin build with the Adreno kernels, which refuse other GPUs, also has ggml-opencl-generic without them. The loader loads
// the generic variant if it scores above 0, and otherwise the plain ggml-opencl if that scores. The generic variant scores GPUs
// that are not Adreno, and 0 if an Adreno is present, which keeps the Adreno kernels for it; the plain one scores an Adreno
// (same name test as ggml_opencl_is_device_supported). No GPU: neither loads.
static int ggml_backend_opencl_score() {
    cl_uint n_platforms = 0;
    if (clGetPlatformIDs(0, nullptr, &n_platforms) != CL_SUCCESS || n_platforms == 0) {
        return 0;
    }
    std::vector<cl_platform_id> platforms(n_platforms);
    if (clGetPlatformIDs(n_platforms, platforms.data(), nullptr) != CL_SUCCESS) {
        return 0;
    }
    bool adreno = false;
    bool other  = false;
    for (cl_platform_id platform : platforms) {
        cl_uint n_devices = 0;
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &n_devices) != CL_SUCCESS || n_devices == 0) {
            continue;
        }
        std::vector<cl_device_id> devices(n_devices);
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, n_devices, devices.data(), nullptr) != CL_SUCCESS) {
            continue;
        }
        for (cl_device_id device : devices) {
            char name[256]    = {};
            char version[256] = {};
            clGetDeviceInfo(device, CL_DEVICE_NAME,    sizeof(name) - 1,    name,    nullptr);
            clGetDeviceInfo(device, CL_DEVICE_VERSION, sizeof(version) - 1, version, nullptr);
            if (strstr(name, "Adreno") || strstr(name, "Qualcomm") || strstr(version, "Adreno")) {
                adreno = true;
            } else {
                other = true;
            }
        }
    }
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    const bool adreno_variant = true;
#else
    const bool adreno_variant = false;
#endif
    return adreno_variant ? (adreno ? 20 : 0) : (other && !adreno ? 10 : 0);
}

GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_opencl_score)
#endif

//------------------------------------------------------------------------------
// Debugging utils
//------------------------------------------------------------------------------
#if 0
#define QK4_0 32
typedef struct {
    ggml_fp16_t d;          // delta
    uint8_t qs[QK4_0 / 2];  // nibbles / quants
} block_q4_0;
static_assert(sizeof(block_q4_0) == sizeof(ggml_fp16_t) + QK4_0 / 2,
    "wrong q4_0 block size/padding");

#define QK_MXFP4 32

#include <math.h>
#ifdef __cplusplus
#include "half.hpp"
#endif

static void dump_tensor(ggml_backend_t backend, const struct ggml_tensor * tensor) {
    void * buf = malloc(ggml_nbytes(tensor));

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;
    cl_command_queue queue = backend_ctx->queue;
#ifdef GGML_OPENCL_SOA_Q
    void * buf_q;
    void * buf_d;
#endif

    // Make sure everything is done.
    CL_CHECK(clFinish(queue));

#ifdef GGML_OPENCL_SOA_Q
    if (tensor->type == GGML_TYPE_Q4_0) {
        ggml_tensor_extra_cl_q4_0 * extra = (ggml_tensor_extra_cl_q4_0 *) tensor->extra;
        GGML_ASSERT(extra);

        size_t size_q = ggml_nelements(tensor)/QK4_0 * QK4_0/2;
        size_t size_d = ggml_nelements(tensor)/QK4_0 * sizeof(ggml_fp16_t);
        GGML_ASSERT(size_q + size_d == ggml_nbytes(tensor));
        buf_q = malloc(size_q);
        buf_d = malloc(size_d);

        CL_CHECK(clEnqueueReadBuffer(queue, extra->q, CL_TRUE, 0, size_q, buf_q, 0, NULL, NULL));
        CL_CHECK(clEnqueueReadBuffer(queue, extra->d, CL_TRUE, 0, size_d, buf_d, 0, NULL, NULL));
        CL_CHECK(clFinish(queue));
    } else if (tensor->type == GGML_TYPE_MXFP4) {
        ggml_tensor_extra_cl_mxfp4 * extra = (ggml_tensor_extra_cl_mxfp4 *) tensor->extra;
        GGML_ASSERT(extra);

        size_t size_q = ggml_nelements(tensor)/QK_MXFP4 * QK_MXFP4/2;
        size_t size_e = ggml_nelements(tensor)/QK_MXFP4 * sizeof(char);
        GGML_ASSERT(size_q + size_e == ggml_nbytes(tensor));
        buf_q = malloc(size_q);
        buf_d = malloc(size_e);

        CL_CHECK(clEnqueueReadBuffer(queue, extra->q, CL_TRUE, 0, size_q, buf_q, 0, NULL, NULL));
        CL_CHECK(clEnqueueReadBuffer(queue, extra->e, CL_TRUE, 0, size_e, buf_d, 0, NULL, NULL));
        CL_CHECK(clFinish(queue));
    } else {
        // Read out the tensor from GPU memory.
        ggml_tensor_extra_cl * extra = (ggml_tensor_extra_cl *) tensor->extra;
        GGML_ASSERT(extra);

        CL_CHECK(clEnqueueReadBuffer(queue, extra->data_device, CL_TRUE,
        extra->offset, ggml_nbytes(tensor), buf, 0, NULL, NULL));
        CL_CHECK(clFinish(queue));
    }
#else
    // Read out the tensor from GPU memory.
    ggml_tensor_extra_cl * extra = (ggml_tensor_extra_cl *) tensor->extra;
    GGML_ASSERT(extra);

    CL_CHECK(clEnqueueReadBuffer(queue, extra->data_device, CL_TRUE,
        extra->offset, ggml_nbytes(tensor), buf, 0, NULL, NULL));
    CL_CHECK(clFinish(queue));
#endif // GGML_OPENCL_SOA_Q

    // Open file and dump.
    char fname[512];
    snprintf(fname, sizeof(fname), "./tensor-dumps/%s.txt", tensor->name);
    FILE * f = fopen(fname, "w");
    if (!f) {
        printf("Failed to open %s\n", fname);
        return;
    }

    if (tensor->type == GGML_TYPE_F32) {
        float * data = (float *) buf;
        for (int i = 0; i < ggml_nelements(tensor); ++i) {
            if (isnan(data[i])) {
                printf("NaN found: %s\n", tensor->name);
                break;
            }
            fprintf(f, "%f\n", data[i]);
        }
    } else if (tensor->type == GGML_TYPE_I32) {
        int * data = (int *) buf;
        for (int i = 0; i < ggml_nelements(tensor); ++i) {
            if (isnan(data[i])) {
                printf("NaN found: %s\n", tensor->name);
                break;
            }
            fprintf(f, "%d\n", data[i]);
        }
    } else if (tensor->type == GGML_TYPE_F16) {
#ifdef __cplusplus
        half_float::half * data = (half_float::half *) buf;
        for (int i = 0; i < ggml_nelements(tensor); ++i) {
            if (std::isnan(data[i])) {
                printf("NaN found: %s\n", tensor->name);
                break;
            }
            fprintf(f, "%f\n", float(data[i]));
        }
#endif
    } else if (tensor->type == GGML_TYPE_Q4_0) {
#ifdef GGML_OPENCL_SOA_Q
        ggml_fp16_t * data_d = (ggml_fp16_t *)buf_d;
        unsigned char * data_q = (unsigned char *)buf_q;

        for (int i = 0; i < ggml_nelements(tensor)/QK4_0; ++i) {
            fprintf(f, "%04x, ", data_d[i]);
            for (int k = 0; k < QK4_0/2; ++k) {
                fprintf(f, "%02x, ", data_q[k]);
            }
            fprintf(f, "\n");
            data_q += QK4_0/2;
        }
        free(buf_d);
        free(buf_q);
#else
        block_q4_0 * data = (block_q4_0 *) buf;
        for (int i = 0; i < ggml_nelements(tensor)/QK4_0; ++i) {
            fprintf(f, "%04x, ", data[i].d);
            for (int k = 0; k < QK4_0/2; ++k) {
                fprintf(f, "%02x, ", data[i].qs[k]);
            }
            fprintf(f, "\n");
        }
#endif // GGML_OPENCL_SOA_Q
    }
    free(buf);
    fflush(f);
    fclose(f);
}
#else
#define dump_tensor(tensor)
#endif

//------------------------------------------------------------------------------
// Ops
//------------------------------------------------------------------------------

static bool ggml_cl_can_mul_mat(const struct ggml_tensor * src0, const struct ggml_tensor * src1, struct ggml_tensor * dst) {
    const int64_t ne10 = src1->ne[0];

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];

    // TODO: find the optimal values for these
    return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) &&
            src1->type == GGML_TYPE_F32 &&
             dst->type == GGML_TYPE_F32 &&
            (ne0 >= 32 && ne1 >= 32 && ne10 >= 32);
}

//------------------------------------------------------------------------------
// Op offloading
//------------------------------------------------------------------------------

typedef void (*ggml_cl_func_t)(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

static void ggml_cl_nop(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(backend);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
}

static bool ggml_cl_compute_forward(ggml_backend_t backend, struct ggml_tensor * tensor) {
    ggml_cl_func_t func = nullptr;

    ggml_tensor * src0 = tensor->src[0];
    ggml_tensor * src1 = tensor->src[1];

    const bool any_on_device = tensor->extra
        || (src0 != nullptr && src0->extra)
        || (src1 != nullptr && src1->extra);

    switch (tensor->op) {
        case GGML_OP_GET_ROWS:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_get_rows;
            break;
        case GGML_OP_SET_ROWS:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_set_rows;
            break;
        case GGML_OP_CPY:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_cpy;
            break;
        case GGML_OP_SET:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_set;
            break;
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_dup;
            break;
        case GGML_OP_ADD:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_add;
            break;
        case GGML_OP_ADD_ID:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_add_id;
            break;
        case GGML_OP_MUL:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_mul;
            break;
        case GGML_OP_DIV:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_div;
            break;
        case GGML_OP_SUB:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_sub;
            break;
        case GGML_OP_LOG:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_log;
            break;
        case GGML_OP_SQR:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_sqr;
            break;
        case GGML_OP_SQRT:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_sqrt;
            break;
        case GGML_OP_MEAN:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_mean;
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(tensor)) {
                case GGML_UNARY_OP_GELU:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_gelu;
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_gelu_erf;
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_gelu_quick;
                    break;
                case GGML_UNARY_OP_SILU:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_silu;
                    break;
                case GGML_UNARY_OP_RELU:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_relu;
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_sigmoid;
                    break;
                case GGML_UNARY_OP_TANH:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_tanh;
                    break;
                case GGML_UNARY_OP_NEG:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_neg;
                    break;
                case GGML_UNARY_OP_EXP:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_exp;
                    break;
                case GGML_UNARY_OP_EXPM1:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_expm1;
                    break;
                case GGML_UNARY_OP_ABS:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_abs;
                    break;
                case GGML_UNARY_OP_SGN:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_sgn;
                    break;
                case GGML_UNARY_OP_STEP:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_step;
                    break;
                case GGML_UNARY_OP_ELU:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_elu;
                    break;
                case GGML_UNARY_OP_XIELU:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_xielu;
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_hardswish;
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_hardsigmoid;
                    break;
                case GGML_UNARY_OP_FLOOR:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_floor;
                    break;
                case GGML_UNARY_OP_CEIL:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_ceil;
                    break;
                case GGML_UNARY_OP_ROUND:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_round;
                    break;
                case GGML_UNARY_OP_TRUNC:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_trunc;
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_softplus;
                    break;
                default:
                    return false;
            } break;
        case GGML_OP_GLU:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_glu;
            break;
        case GGML_OP_TRI:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_tri;
            break;
        case GGML_OP_FILL:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_fill;
            break;
        case GGML_OP_ARANGE:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_arange;
            break;
        case GGML_OP_CLAMP:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_clamp;
            break;
        case GGML_OP_NORM:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_norm;
            break;
        case GGML_OP_RMS_NORM:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_rms_norm;
            break;
        case GGML_OP_L2_NORM:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_l2_norm;
            break;
        case GGML_OP_GROUP_NORM:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_group_norm;
            break;
        case GGML_OP_REPEAT:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_repeat;
            break;
        case GGML_OP_PAD:
            if (!any_on_device) {
                return false;
            }
            ggml_cl_pad(backend, tensor->src[0], tensor);
            return true;
        case GGML_OP_UPSCALE:
            if (!any_on_device) {
                return false;
            }
            ggml_cl_upscale(backend, tensor->src[0], tensor);
            return true;
        case GGML_OP_CONV_2D:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_conv_2d;
            break;
        case GGML_OP_CONV_2D_DW:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_conv2_dw;
            break;
        case GGML_OP_SSM_CONV:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_ssm_conv;
            break;
        case GGML_OP_SSM_SCAN:
            if (!any_on_device) {
                return false;
            }
            // SSM_SCAN has 7 source tensors, so it cannot use the standard
            // (src0, src1, dst) func signature. Dispatch directly and return.
            ggml_cl_ssm_scan(backend, tensor);
            return true;
        case GGML_OP_GATED_DELTA_NET:
            if (!any_on_device) {
                return false;
            }
            // GDN has 6 source tensors, so it cannot use the standard
            // (src0, src1, dst) func signature. Dispatch directly and return.
            ggml_cl_gated_delta_net(backend, tensor);
            return true;
        case GGML_OP_CONCAT:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_concat;
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            if (!any_on_device) {
                return false;
            }
            ggml_cl_timestep_embedding(backend, tensor->src[0], tensor);
            return true;
        case GGML_OP_MUL_MAT:
            if (!any_on_device && !ggml_cl_can_mul_mat(tensor->src[0], tensor->src[1], tensor)) {
                return false;
            }
            func = ggml_cl_mul_mat_ext;
            break;
        case GGML_OP_MUL_MAT_ID:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_mul_mat_ext;
            break;
        case GGML_OP_SCALE:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_scale;
            break;
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_nop;
            break;
        case GGML_OP_DIAG:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_diag;
            break;
        case GGML_OP_SOFT_MAX:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_soft_max;
            break;
        case GGML_OP_ROPE:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_rope;
            break;
        case GGML_OP_SOLVE_TRI:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_solve_tri;
            break;
        case GGML_OP_IM2COL:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_im2col;
            break;
        case GGML_OP_IM2COL_3D:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_im2col_3d;
            break;
        case GGML_OP_ARGMAX:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_argmax;
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            func = ggml_cl_lightning_indexer;
            break;
        case GGML_OP_TOP_K:
            func = ggml_cl_top_k;
            break;
        case GGML_OP_TOP_K_MASK:
            func = ggml_cl_top_k_mask;
            break;
        case GGML_OP_ARGSORT:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_argsort;
            break;
        case GGML_OP_SUM_ROWS:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_sum_rows;
            break;
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            func = ggml_cl_dsv4_hc;
            break;
        case GGML_OP_CUMSUM:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_cumsum;
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            if (!any_on_device) {
                return false;
            }
            ggml_cl_flash_attn(backend, tensor->src[0], tensor->src[1], tensor);
            return true;
        default:
            return false;
    }

    func(backend, tensor->src[0], tensor->src[1], tensor);
    return true;
}
