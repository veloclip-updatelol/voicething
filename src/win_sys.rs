use std::path::PathBuf;

#[cfg(target_os = "windows")]
use windows::core::w;
#[cfg(target_os = "windows")]
use windows::Win32::Foundation::HANDLE;
#[cfg(target_os = "windows")]
use windows::Win32::Media::{timeBeginPeriod, timeEndPeriod};
#[cfg(target_os = "windows")]
use windows::Win32::System::Console::{AttachConsole, ATTACH_PARENT_PROCESS};
#[cfg(target_os = "windows")]
use windows::Win32::System::Threading::{
    AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW, GetCurrentProcess,
    GetCurrentThread, ProcessPowerThrottling, SetPriorityClass, SetProcessInformation,
    SetThreadPriority, HIGH_PRIORITY_CLASS, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
    PROCESS_POWER_THROTTLING_STATE, THREAD_PRIORITY_HIGHEST,
};

pub struct MmcssGuard {
    #[cfg(target_os = "windows")]
    handle: Option<HANDLE>,
}

impl Drop for MmcssGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        if let Some(h) = self.handle.take() {
            unsafe {
                let _ = AvRevertMmThreadCharacteristics(h);
            }
        }
    }
}

pub struct TimerResolutionGuard {
    period_ms: u32,
}

impl Drop for TimerResolutionGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        if self.period_ms > 0 {
            unsafe {
                let _ = timeEndPeriod(self.period_ms);
            }
        }
    }
}

pub fn enable_high_res_timer() -> TimerResolutionGuard {
    #[cfg(target_os = "windows")]
    unsafe {
        if timeBeginPeriod(1) == 0 {
            return TimerResolutionGuard { period_ms: 1 };
        }
    }
    TimerResolutionGuard { period_ms: 0 }
}

pub fn attach_parent_console() {
    #[cfg(target_os = "windows")]
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

pub fn apply_process_optimizations() {
    #[cfg(target_os = "windows")]
    unsafe {
        let process = GetCurrentProcess();
        let _ = SetPriorityClass(process, HIGH_PRIORITY_CLASS);

        let throttling = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED
                | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
            StateMask: 0,
        };
        let _ = SetProcessInformation(
            process,
            ProcessPowerThrottling,
            (&throttling as *const PROCESS_POWER_THROTTLING_STATE).cast(),
            std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        );
    }
}

pub fn promote_audio_thread() -> MmcssGuard {
    #[cfg(target_os = "windows")]
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        let mut task_index: u32 = 0;
        let handle = AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut task_index).ok();
        return MmcssGuard { handle };
    }
    #[cfg(not(target_os = "windows"))]
    MmcssGuard {}
}

pub fn promote_worker_thread() {
    #[cfg(target_os = "windows")]
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
}

pub fn setup_runtime_dll_paths() -> Result<PathBuf, String> {
    let mut candidate_dirs: Vec<PathBuf> = Vec::new();

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidate_dirs.push(exe_dir.join("runtime"));
            candidate_dirs.push(exe_dir.to_path_buf());
        }
    }

    let dist_runtime = PathBuf::from(
        r"c:\Users\maria\Desktop\Voicething\dist\VoiceThingStudio\runtime",
    );
    candidate_dirs.push(dist_runtime);

    let v2_internal = PathBuf::from(
        r"c:\Users\maria\Desktop\Voicething\vcclient_win_cuda_2.1.4-alpha\dist\main\_internal",
    );
    candidate_dirs.push(v2_internal.join("onnxruntime").join("capi"));
    candidate_dirs.push(v2_internal.join("torch").join("lib"));
    candidate_dirs.push(v2_internal);

    let existing_dirs: Vec<PathBuf> = candidate_dirs
        .into_iter()
        .filter(|d| d.is_dir())
        .collect();

    let ort_dll = existing_dirs
        .iter()
        .map(|d| d.join("onnxruntime.dll"))
        .find(|p| p.is_file())
        .ok_or_else(|| {
            "Could not locate onnxruntime.dll in runtime/, exe dir, or vcclient 2.1.4 _internal"
                .to_string()
        })?;

    let current_path = std::env::var_os("PATH").unwrap_or_default();
    let mut all_paths = existing_dirs;
    all_paths.extend(std::env::split_paths(&current_path));
    if let Ok(joined) = std::env::join_paths(all_paths) {
        std::env::set_var("PATH", joined);
    }

    Ok(ort_dll)
}
