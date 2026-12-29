using System;
using System.Collections;
using System.IO;
using System.Linq;
using UnityEngine;

namespace PogoCat
{
    /// <summary>
    /// Closes the game the way a player does, to see that it ends cleanly and keeps the save: -close menu | drivers | level:3 | won:1 | pause:2 | race:5, after -after seconds (3).
    /// The code the program ends with has to be read from outside (Tests/salem2/code/close.sh).
    /// </summary>
    public static partial class DevTools
    {
        static IEnumerator CloseTest(GameRoot g)
        {
            string dir = Arg("-out"); Directory.CreateDirectory(dir); var at = Arg("-close").Split(':'); int id = at.Length > 1 ? int.Parse(at[1]) : 1; float after = float.Parse(Arg("-after", "3"), System.Globalization.CultureInfo.InvariantCulture); int errors = 0; Application.logMessageReceived += (m, s, t) => { if (t == LogType.Exception || t == LogType.Error || t == LogType.Assert) errors++; };
            KartScreen(g, 1600, 900); IEnumerator Draw() { while (true) { yield return null; if (Time.frameCount % 3 == 0) { Canvas.ForceUpdateCanvases(); SeaMirror.Now(); g.cam.cam.Render(); } } } /* without a window nothing is drawn by itself */ g.StartCoroutine(Draw()); yield return new WaitForSecondsRealtime(1); UseBot = true; float t1 = Time.realtimeSinceStartup;
            switch (at[0])
            {
                case "drivers": g.PlaceMenuCamera(); g.ui.Show(Screens.KartDrivers); break;
                case "level": case "pause": case "won": g.Play(id); while (g.state != GameRoot.State.Playing) yield return null; if (at[0] == "won") { Time.captureFramerate = 30; g.bot = new AutoPilot(g.pogo, g.level); float t0 = Time.time; while (g.state != GameRoot.State.Won && Time.time - t0 < 150) yield return null; Time.captureFramerate = 0; } break;
                case "race": g.LoadKart(id, 21); break;
                default: g.PlaceMenuCamera(); g.ui.Show(Screens.Title); break;
            }
            float ready = Time.realtimeSinceStartup - t1, worst = 0, slow = 0; for (float t = 0; t < after; t += Time.unscaledDeltaTime) { yield return null; worst = Mathf.Max(worst, Time.unscaledDeltaTime); if (Time.unscaledDeltaTime > 0.025f) slow += Time.unscaledDeltaTime; } if (at[0] == "pause") { g.Pause(); yield return new WaitForSecondsRealtime(0.5f); }
            File.WriteAllText(Path.Combine(dir, "close.txt"), $"{(errors == 0 ? "PASS" : "FAIL")} {Arg("-close")} state {g.state} frame {Time.frameCount} errors {errors} ready after {ready:F2} s, longest frame {worst * 1000:F0} ms, frames over 25 ms {slow * 1000:F0} ms in all\n");
            SaveData.I.sensitivity = 1.37f; Application.Quit();            // like the cross of the window: only what the game does by itself while it closes can save this
        }
    }
}
