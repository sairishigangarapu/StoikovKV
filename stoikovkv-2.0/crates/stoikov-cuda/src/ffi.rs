//! Audited dynamic FFI to NVIDIA CUDA Driver API (`libcuda.so.1`) and NVRTC (`libnvrtc.so.13`).
//! All `unsafe` CUDA FFI calls are isolated inside this module with safe RAII wrappers.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::marker::PhantomData;
use std::ptr;
use std::sync::Arc;
use stoikov_core::{StoikovError, StoikovResult};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUdeviceptr = u64;
pub type NvrtcProgram = *mut c_void;
pub type NvrtcResult = c_int;

const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> StoikovResult<T> {
    let cname = CString::new(name).map_err(|e| StoikovError::Internal(e.to_string()))?;
    let sym = libc::dlsym(handle, cname.as_ptr());
    if sym.is_null() {
        return Err(StoikovError::BackendUnavailable(format!(
            "dlsym failed for '{name}'"
        )));
    }
    Ok(std::mem::transmute_copy(&sym))
}

struct CudaApi {
    _cuda_lib: *mut c_void,
    _nvrtc_lib: *mut c_void,
    cu_init: unsafe extern "C" fn(c_uint) -> CUresult,
    cu_device_get: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    cu_ctx_create: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    cu_ctx_sync: unsafe extern "C" fn() -> CUresult,
    cu_ctx_destroy: unsafe extern "C" fn(CUcontext) -> CUresult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cu_mem_get_info: Option<unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult>,
    cu_memcpy_htod: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cu_memset_d8: unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult,
    cu_module_load_data: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    cu_module_unload: unsafe extern "C" fn(CUmodule) -> CUresult,
    cu_module_get_function:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    cu_stream_create: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    cu_stream_sync: unsafe extern "C" fn(CUstream) -> CUresult,
    cu_stream_destroy: unsafe extern "C" fn(CUstream) -> CUresult,
    cu_stream_begin_capture: unsafe extern "C" fn(CUstream, c_int) -> CUresult,
    cu_stream_end_capture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    cu_graph_instantiate_flags:
        Option<unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult>,
    cu_graph_launch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    cu_graph_exec_destroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
    cu_graph_destroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    nvrtc_create_program: unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> NvrtcResult,
    nvrtc_compile_program:
        unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult,
    nvrtc_get_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    nvrtc_get_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    nvrtc_get_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    nvrtc_get_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    nvrtc_destroy_program: unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult,
}

unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

impl CudaApi {
    fn load() -> StoikovResult<Self> {
        unsafe {
            let cuda_name = CString::new("libcuda.so.1").unwrap();
            let cuda_lib = libc::dlopen(cuda_name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_GLOBAL);
            if cuda_lib.is_null() {
                return Err(StoikovError::BackendUnavailable(
                    "libcuda.so.1 not available".into(),
                ));
            }

            // Preload libnvrtc-builtins so NVRTC compiles without requiring LD_LIBRARY_PATH
            let mut builtins_candidates: Vec<String> = Vec::new();
            if let Ok(p) = std::env::var("NVRTC_BUILTINS_PATH") {
                builtins_candidates.push(p);
            }
            builtins_candidates.extend([
                "libnvrtc-builtins.so.13.0".into(),
                "libnvrtc-builtins.so.12.6".into(),
                "libnvrtc-builtins.so".into(),
                "/home/sairishi/.local/lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc-builtins.so.13.0".into(),
            ]);
            for b_cand in &builtins_candidates {
                if let Ok(cb) = CString::new(b_cand.as_str()) {
                    let h = libc::dlopen(cb.as_ptr(), libc::RTLD_LAZY | libc::RTLD_GLOBAL);
                    if !h.is_null() {
                        break;
                    }
                }
            }

            let mut nvrtc_candidates: Vec<String> = Vec::new();
            if let Ok(p) = std::env::var("NVRTC_LIB_PATH") {
                nvrtc_candidates.push(p);
            }
            nvrtc_candidates.extend([
                "libnvrtc.so.13".into(),
                "libnvrtc.so.12".into(),
                "libnvrtc.so".into(),
                "/home/sairishi/.local/lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13"
                    .into(),
                "/usr/local/lib/ollama/mlx_cuda_v13/libnvrtc.so.13".into(),
            ]);

            let mut nvrtc_lib = ptr::null_mut();
            for cand in &nvrtc_candidates {
                if let Ok(c) = CString::new(cand.as_str()) {
                    let h = libc::dlopen(c.as_ptr(), libc::RTLD_LAZY | libc::RTLD_GLOBAL);
                    if !h.is_null() {
                        nvrtc_lib = h;
                        break;
                    }
                }
            }
            if nvrtc_lib.is_null() {
                return Err(StoikovError::BackendUnavailable(
                    "libnvrtc.so not available (set NVRTC_LIB_PATH)".into(),
                ));
            }

            Ok(Self {
                _cuda_lib: cuda_lib,
                _nvrtc_lib: nvrtc_lib,
                cu_init: load_sym(cuda_lib, "cuInit")?,
                cu_device_get: load_sym(cuda_lib, "cuDeviceGet")?,
                cu_device_get_name: load_sym(cuda_lib, "cuDeviceGetName")?,
                cu_device_get_attribute: load_sym(cuda_lib, "cuDeviceGetAttribute")?,
                cu_ctx_create: load_sym(cuda_lib, "cuCtxCreate_v2")
                    .or_else(|_| load_sym(cuda_lib, "cuCtxCreate"))?,
                cu_ctx_sync: load_sym(cuda_lib, "cuCtxSynchronize")?,
                cu_ctx_destroy: load_sym(cuda_lib, "cuCtxDestroy_v2")
                    .or_else(|_| load_sym(cuda_lib, "cuCtxDestroy"))?,
                cu_mem_alloc: load_sym(cuda_lib, "cuMemAlloc_v2")?,
                cu_mem_free: load_sym(cuda_lib, "cuMemFree_v2")?,
                cu_mem_get_info: load_sym(cuda_lib, "cuMemGetInfo_v2").ok(),
                cu_memcpy_htod: load_sym(cuda_lib, "cuMemcpyHtoD_v2")?,
                cu_memcpy_dtoh: load_sym(cuda_lib, "cuMemcpyDtoH_v2")?,
                cu_memset_d8: load_sym(cuda_lib, "cuMemsetD8_v2")?,
                cu_module_load_data: load_sym(cuda_lib, "cuModuleLoadData")?,
                cu_module_unload: load_sym(cuda_lib, "cuModuleUnload")?,
                cu_module_get_function: load_sym(cuda_lib, "cuModuleGetFunction")?,
                cu_launch_kernel: load_sym(cuda_lib, "cuLaunchKernel")?,
                cu_stream_create: load_sym(cuda_lib, "cuStreamCreate")?,
                cu_stream_sync: load_sym(cuda_lib, "cuStreamSynchronize")?,
                cu_stream_destroy: load_sym(cuda_lib, "cuStreamDestroy_v2")
                    .or_else(|_| load_sym(cuda_lib, "cuStreamDestroy"))?,
                cu_stream_begin_capture: load_sym(cuda_lib, "cuStreamBeginCapture_v2")
                    .or_else(|_| load_sym(cuda_lib, "cuStreamBeginCapture"))?,
                cu_stream_end_capture: load_sym(cuda_lib, "cuStreamEndCapture")?,
                cu_graph_instantiate_flags: load_sym(cuda_lib, "cuGraphInstantiateWithFlags").ok(),
                cu_graph_launch: load_sym(cuda_lib, "cuGraphLaunch")?,
                cu_graph_exec_destroy: load_sym(cuda_lib, "cuGraphExecDestroy")?,
                cu_graph_destroy: load_sym(cuda_lib, "cuGraphDestroy")?,
                nvrtc_create_program: load_sym(nvrtc_lib, "nvrtcCreateProgram")?,
                nvrtc_compile_program: load_sym(nvrtc_lib, "nvrtcCompileProgram")?,
                nvrtc_get_ptx_size: load_sym(nvrtc_lib, "nvrtcGetPTXSize")?,
                nvrtc_get_ptx: load_sym(nvrtc_lib, "nvrtcGetPTX")?,
                nvrtc_get_log_size: load_sym(nvrtc_lib, "nvrtcGetProgramLogSize")?,
                nvrtc_get_log: load_sym(nvrtc_lib, "nvrtcGetProgramLog")?,
                nvrtc_destroy_program: load_sym(nvrtc_lib, "nvrtcDestroyProgram")?,
            })
        }
    }
}

fn check_cu(res: CUresult, op: &str) -> StoikovResult<()> {
    if res == 0 {
        Ok(())
    } else {
        Err(StoikovError::Internal(format!("CUDA error {res} in {op}")))
    }
}

/// Safe RAII CUDA context owning a device handle.
pub struct CudaContext {
    api: Arc<CudaApi>,
    ctx: CUcontext,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn new(device_ordinal: i32) -> StoikovResult<Self> {
        let api = Arc::new(CudaApi::load()?);
        unsafe {
            check_cu((api.cu_init)(0), "cuInit")?;
            let mut dev: CUdevice = 0;
            check_cu((api.cu_device_get)(&mut dev, device_ordinal), "cuDeviceGet")?;
            let mut name_buf = [0i8; 256];
            check_cu(
                (api.cu_device_get_name)(name_buf.as_mut_ptr(), 256, dev),
                "cuDeviceGetName",
            )?;
            let device_name = CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .to_string();
            let mut major = 8;
            let mut minor = 0;
            let _ = (api.cu_device_get_attribute)(
                &mut major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            );
            let _ = (api.cu_device_get_attribute)(
                &mut minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                dev,
            );
            let mut ctx: CUcontext = ptr::null_mut();
            check_cu((api.cu_ctx_create)(&mut ctx, 0, dev), "cuCtxCreate")?;
            Ok(Self {
                api,
                ctx,
                device_name,
                cc_major: major,
                cc_minor: minor,
            })
        }
    }

    pub fn compile_and_load_module(&self, src: &str, arch_flag: &str) -> StoikovResult<CudaModule> {
        unsafe {
            let c_src = CString::new(src).map_err(|e| StoikovError::Internal(e.to_string()))?;
            let c_name = CString::new("stoikov_kernels.cu").unwrap();
            let mut prog: NvrtcProgram = ptr::null_mut();
            let rc = (self.api.nvrtc_create_program)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            );
            if rc != 0 {
                return Err(StoikovError::Internal(format!(
                    "nvrtcCreateProgram failed: {rc}"
                )));
            }
            let opt_arch = CString::new(arch_flag).unwrap();
            let opt_fast = CString::new("--use_fast_math").unwrap();
            let opts = [opt_arch.as_ptr(), opt_fast.as_ptr()];
            let crc = (self.api.nvrtc_compile_program)(prog, opts.len() as c_int, opts.as_ptr());
            if crc != 0 {
                let mut log_sz = 0usize;
                let _ = (self.api.nvrtc_get_log_size)(prog, &mut log_sz);
                let mut log_buf = vec![0u8; log_sz.max(1)];
                let _ = (self.api.nvrtc_get_log)(prog, log_buf.as_mut_ptr() as *mut c_char);
                let _ = (self.api.nvrtc_destroy_program)(&mut prog);
                let msg = String::from_utf8_lossy(&log_buf);
                return Err(StoikovError::Internal(format!(
                    "NVRTC compile failed ({crc}): {msg}"
                )));
            }
            let mut ptx_sz = 0usize;
            let _ = (self.api.nvrtc_get_ptx_size)(prog, &mut ptx_sz);
            let mut ptx = vec![0u8; ptx_sz];
            let _ = (self.api.nvrtc_get_ptx)(prog, ptx.as_mut_ptr() as *mut c_char);
            let _ = (self.api.nvrtc_destroy_program)(&mut prog);

            let mut module: CUmodule = ptr::null_mut();
            check_cu(
                (self.api.cu_module_load_data)(&mut module, ptx.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
            Ok(CudaModule {
                api: Arc::clone(&self.api),
                module,
            })
        }
    }

    pub fn alloc_zeros<T>(&self, len: usize) -> StoikovResult<CudaBuffer<T>> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| StoikovError::Validation("GPU alloc size overflow".into()))?
            .max(1);
        let mut ptr: CUdeviceptr = 0;
        unsafe {
            check_cu((self.api.cu_mem_alloc)(&mut ptr, bytes), "cuMemAlloc")?;
            check_cu((self.api.cu_memset_d8)(ptr, 0, bytes), "cuMemsetD8")?;
        }
        Ok(CudaBuffer {
            api: Arc::clone(&self.api),
            ptr,
            bytes,
            _marker: PhantomData,
        })
    }

    pub fn alloc_and_copy<T>(&self, host: &[T]) -> StoikovResult<CudaBuffer<T>> {
        let buf = self.alloc_zeros::<T>(host.len())?;
        if !host.is_empty() {
            let bytes = std::mem::size_of_val(host);
            unsafe {
                check_cu(
                    (self.api.cu_memcpy_htod)(buf.ptr, host.as_ptr() as *const c_void, bytes),
                    "cuMemcpyHtoD",
                )?;
            }
        }
        Ok(buf)
    }

    pub fn create_stream(&self) -> StoikovResult<CudaStream> {
        let mut s: CUstream = ptr::null_mut();
        unsafe {
            check_cu((self.api.cu_stream_create)(&mut s, 0), "cuStreamCreate")?;
        }
        Ok(CudaStream {
            api: Arc::clone(&self.api),
            stream: s,
        })
    }

    /// Launches a compiled CUDA kernel function on the specified stream.
    ///
    /// # Safety
    /// Caller must ensure `func`, `stream`, and all pointers inside `args` match the kernel ABI.
    pub unsafe fn launch_kernel(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: CUstream,
        args: &mut [*mut c_void],
    ) -> StoikovResult<()> {
        unsafe {
            check_cu(
                (self.api.cu_launch_kernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_mem_bytes,
                    stream,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }

    pub fn synchronize(&self) -> StoikovResult<()> {
        unsafe { check_cu((self.api.cu_ctx_sync)(), "cuCtxSynchronize") }
    }

    /// Queries live `(free_bytes, total_bytes)` of GPU VRAM via `cuMemGetInfo_v2`.
    pub fn mem_get_info(&self) -> StoikovResult<(usize, usize)> {
        let f = self.api.cu_mem_get_info.ok_or_else(|| {
            StoikovError::BackendUnavailable("cuMemGetInfo_v2 unavailable".into())
        })?;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        unsafe {
            check_cu(f(&mut free_b, &mut total_b), "cuMemGetInfo_v2")?;
        }
        Ok((free_b, total_b))
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                let _ = (self.api.cu_ctx_destroy)(self.ctx);
            }
        }
    }
}

pub struct CudaModule {
    api: Arc<CudaApi>,
    module: CUmodule,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn get_function(&self, name: &str) -> StoikovResult<CUfunction> {
        let cname = CString::new(name).map_err(|e| StoikovError::Internal(e.to_string()))?;
        let mut func: CUfunction = ptr::null_mut();
        unsafe {
            check_cu(
                (self.api.cu_module_get_function)(&mut func, self.module, cname.as_ptr()),
                "cuModuleGetFunction",
            )?;
        }
        Ok(func)
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = (self.api.cu_module_unload)(self.module);
            }
        }
    }
}

pub struct CudaBuffer<T> {
    api: Arc<CudaApi>,
    ptr: CUdeviceptr,
    bytes: usize,
    _marker: PhantomData<T>,
}

impl<T> CudaBuffer<T> {
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    pub fn byte_len(&self) -> usize {
        self.bytes
    }

    pub fn copy_to_host(&self, len: usize) -> StoikovResult<Vec<T>>
    where
        T: Default + Clone,
    {
        let mut out = vec![T::default(); len];
        let copy_bytes = len * std::mem::size_of::<T>();
        if copy_bytes > self.bytes {
            return Err(StoikovError::Validation(
                "copy_to_host exceeds GPU buffer size".into(),
            ));
        }
        if copy_bytes > 0 {
            unsafe {
                check_cu(
                    (self.api.cu_memcpy_dtoh)(
                        out.as_mut_ptr() as *mut c_void,
                        self.ptr,
                        copy_bytes,
                    ),
                    "cuMemcpyDtoH",
                )?;
            }
        }
        Ok(out)
    }
}

impl<T> Drop for CudaBuffer<T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.api.cu_mem_free)(self.ptr);
            }
        }
    }
}

pub struct CudaStream {
    api: Arc<CudaApi>,
    pub stream: CUstream,
}

impl CudaStream {
    pub fn synchronize(&self) -> StoikovResult<()> {
        unsafe {
            check_cu(
                (self.api.cu_stream_sync)(self.stream),
                "cuStreamSynchronize",
            )
        }
    }

    pub fn begin_capture(&self) -> StoikovResult<()> {
        unsafe {
            check_cu(
                (self.api.cu_stream_begin_capture)(self.stream, 0),
                "cuStreamBeginCapture",
            )
        }
    }

    pub fn end_capture_and_instantiate(&self) -> StoikovResult<CudaGraphExec> {
        unsafe {
            let mut graph: CUgraph = ptr::null_mut();
            check_cu(
                (self.api.cu_stream_end_capture)(self.stream, &mut graph),
                "cuStreamEndCapture",
            )?;
            let mut exec: CUgraphExec = ptr::null_mut();
            let inst_fn = self.api.cu_graph_instantiate_flags.ok_or_else(|| {
                StoikovError::BackendUnavailable("cuGraphInstantiateWithFlags unavailable".into())
            })?;
            let rc = inst_fn(&mut exec, graph, 0);
            let _ = (self.api.cu_graph_destroy)(graph);
            check_cu(rc, "cuGraphInstantiateWithFlags")?;
            Ok(CudaGraphExec {
                api: Arc::clone(&self.api),
                exec,
            })
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                let _ = (self.api.cu_stream_destroy)(self.stream);
            }
        }
    }
}

pub struct CudaGraphExec {
    api: Arc<CudaApi>,
    exec: CUgraphExec,
}

impl CudaGraphExec {
    pub fn launch(&self, stream: &CudaStream) -> StoikovResult<()> {
        unsafe {
            check_cu(
                (self.api.cu_graph_launch)(self.exec, stream.stream),
                "cuGraphLaunch",
            )
        }
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = (self.api.cu_graph_exec_destroy)(self.exec);
            }
        }
    }
}
