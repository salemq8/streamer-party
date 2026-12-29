#if UNITY_STANDALONE_WIN && !UNITY_EDITOR
using System;
using System.Runtime.InteropServices;
using UnityEngine;

namespace PogoCat
{
    /// <summary>
    /// Ends the program as soon as everything is saved. Left to itself the engine first writes a file of compiled drawing programs (dx12_pso_cache_lib.bin in the temporary folder, shared by all versions of the game)
    /// and may read shaders for it that it has already thrown away: then the game crashes while it closes (Unity 6000.5.3f1, D3D12, ID3D12PipelineLibrary::Serialize inside ~GfxDeviceD3D12).
    /// Windows gives back everything a program held, so nothing is lost by leaving out the engine's own clearing up. -slowexit keeps it, for comparison.
    /// </summary>
    static class QuickExit
    {
        [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
        [DllImport("kernel32.dll")] static extern bool TerminateProcess(IntPtr process, uint code);

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        static void Begin() { if (Array.IndexOf(Environment.GetCommandLineArgs(), "-slowexit") < 0) Application.quitting += () => { Debug.Log("[exit] saved, closing"); TerminateProcess(GetCurrentProcess(), (uint)Environment.ExitCode); }; }
    }
}
#endif
