using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEngine;

namespace PogoCat.EditorTools
{
    /// <summary>
    /// Pictures of the NPC_SALEM prefab with the shader and light of the game, framed exactly like the drawings, one file each, so that every picture can lie beside its drawing. Angles, axes and ground lines are those of Source_Art/Salem_New/look.py and posefit.py.
    /// Unity -batchmode -executeMethod PogoCat.EditorTools.SalemShots.Run -out folder [-parts turn,far,poses,round,shoes,faces,setup] [-views "000 045"] [-poses "Wave@0.08+Smile Idle@0+Smile:0.45"] [-zoom 2] [-lift 0.09] [-mat "body=0.78,0.58,0.55,0.04 shoes=0.85,0.30"]
    /// -poses: clip @ part of the clip + shapes. round: these poses and their feet from the front, both sides and the back. -lift: thickness of the extra sole. -mat: tries brightness, emission, rim and gloss of a material without changing the file. -parts setup imports the model and makes the prefab first.
    /// </summary>
    public static class SalemShots
    {
        const float Px = 0.00327f, Eye = 453 * Px;                                                              // metres per drawn pixel; the tilted camera of the drawings turns about the axis of the body at the height of his eyes
        class Frame { public int w, h; public float angle, x, y, size, up; public Frame(int w, int h, float angle, float x, float y, float size, float up) { this.w = w; this.h = h; this.angle = angle; this.x = x; this.y = y; this.size = size; this.up = up; } }     // picture, side he is seen from, axis of the body and ground line in pixels, size against the front view, how many degrees the camera is above him
        static readonly Dictionary<string, Frame> Views = new Dictionary<string, Frame>
        {
            ["000"] = new Frame(627, 610, 0, 326.5f, 581, 1, 4), ["045"] = new Frame(627, 644, 43, 331.5f, 601, 1.007f, 2), ["090"] = new Frame(724, 604, 90, 378, 577, 1, 0), ["135"] = new Frame(570, 636, 135, 322, 595, 1.009f, 5),
            ["180"] = new Frame(570, 618, 180, 316, 588, 1.012f, 6), ["225"] = new Frame(684, 618, 225, 356, 588.5f, 1.015f, 5), ["270"] = new Frame(530, 604, 270, 333, 577, 0.998f, 0), ["315"] = new Frame(530, 650, 317, 304.5f, 599, 1.007f, 2)
        };
        static readonly Dictionary<string, Frame> Poses = new Dictionary<string, Frame> { ["Wave"] = new Frame(493, 642, 0, 250, 608, 1.05f, 4), ["Celebrate"] = new Frame(531, 642, 0, 215, 608, 1.08f, 4), ["WaveBig"] = new Frame(627, 644, 0, 276, 600, 1.06f, 4) };       // Details/Wave, Celebrate, Welcome; every other clip gets the frame of Wave
        static Camera cam; static string outDir; static float zoom; static GameObject root; static SalemNpc npc; static Footing feet; static HumanLimbs limbs; static Animation anim; static SkinnedMeshRenderer[] skins; static readonly Dictionary<string, MeshFilter> twins = new Dictionary<string, MeshFilter>();
        static string Arg(string n, string d) { var a = Environment.GetCommandLineArgs(); int i = Array.IndexOf(a, n); return i >= 0 && i + 1 < a.Length ? a[i + 1] : d; }
        static string[] List(string n, string d) => Arg(n, d).Split(new[] { ' ', ',' }, StringSplitOptions.RemoveEmptyEntries); static float F(string s) => float.Parse(s, CultureInfo.InvariantCulture);

        static void Actor()
        {
            root = UnityEngine.Object.Instantiate(GameAssets.I.salemPrefab); root.transform.position = Vector3.zero; npc = root.GetComponent<SalemNpc>(); npc.liftDepth = F(Arg("-lift", "0.09")); skins = root.GetComponentsInChildren<SkinnedMeshRenderer>(true); var model = root.transform.GetChild(0); anim = model.GetComponent<Animation>(); if (anim == null) anim = model.gameObject.AddComponent<Animation>();
            foreach (var c in npc.clips) { string n = c.name.Substring(c.name.LastIndexOf('|') + 1); if (anim.GetClip(n) == null) anim.AddClip(c, n); } anim.cullingType = AnimationCullingType.AlwaysAnimate; foreach (var s in skins) s.updateWhenOffscreen = true; limbs = new HumanLimbs(model); feet = new Footing(root.transform, limbs);
            foreach (string set in Arg("-mat", "").Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries)) { var kv = set.Split('='); var v = kv[1].Split(',').Select(F).ToArray(); foreach (var s in skins) s.sharedMaterials = s.sharedMaterials.Select(m => { if (m.name != "salem " + kv[0]) return m; var k = new Material(m) { name = m.name }; k.SetColor("_Color", new Color(v[0], v[0], v[0], 1)); int i = 1; foreach (string p in new[] { "_Emission", "_Rim", "_Gloss" }) if (i < v.Length) k.SetFloat(p, v[i++]); return k; }).ToArray(); }
        }
        /// <summary>The moment of a clip, with both feet planted by the same code as in the game.</summary>
        static void Pose(string clip, float part)
        {
            root.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity); foreach (AnimationState x in anim) { x.enabled = false; x.weight = 0; } var s = anim[clip]; s.enabled = true; s.wrapMode = WrapMode.ClampForever; s.time = part * s.length; s.weight = 1; anim.Sample(); feet.Place(Vector3.zero, 0); feet.Stand(0.02f, Vector3.zero, 0, 0, npc.Contact(0), npc.Contact(1), npc.LeftLeg(limbs));
        }
        /// <summary>Shapes by name, "Smile" or "Smile:0.45"; all others go back.</summary>
        static void Face(IEnumerable<string> shapes) { var on = shapes.Select(x => x.Split(':')).ToDictionary(x => x[0], x => x.Length > 1 ? F(x[1]) : 1); foreach (var s in skins) for (int i = 0; i < s.sharedMesh.blendShapeCount; i++) { string n = s.sharedMesh.GetBlendShapeName(i); on.TryGetValue(n.Substring(n.LastIndexOf('.') + 1), out float w); s.SetBlendShapeWeight(i, w * 100); } npc.ShowLift(); }
        /// <summary>Copies of the skinned meshes as they stand now: without a running game the camera does not see a new pose.</summary>
        static void Freeze(Func<string, bool> show)
        {
            foreach (var s in skins)
            {
                if (!twins.TryGetValue(s.name, out var f)) { var g = new GameObject("twin " + s.name); f = g.AddComponent<MeshFilter>(); f.sharedMesh = new Mesh(); g.AddComponent<MeshRenderer>().sharedMaterials = s.sharedMaterials; twins[s.name] = f; }
                s.forceRenderingOff = true; var baked = f.sharedMesh; s.BakeMesh(baked, true); baked.RecalculateBounds(); f.sharedMesh = null; f.sharedMesh = baked; f.transform.SetPositionAndRotation(s.transform.position, s.transform.rotation); f.transform.localScale = s.transform.lossyScale; f.GetComponent<MeshRenderer>().enabled = show(s.name);
            }
        }
        static bool Near(string n) => n != "Salem_Far"; static bool Far(string n) => n == "Salem_Far" || n == "Salem_Eyes";

        /// <summary>No perspective. angle: 0 = from the front, 90 = his right side, 270 = his left side with the extra sole; up: camera above him in degrees; height of the window in metres.</summary>
        static void View(string name, float angle, float up, Vector3 at, float height, float w, float h)
        {
            Vector3 way = Quaternion.Euler(0, angle, 0) * Quaternion.Euler(-up, 0, 0) * Vector3.forward; cam.orthographic = true; cam.orthographicSize = height * 0.5f; cam.aspect = w / h; cam.transform.SetPositionAndRotation(at + way * 6, Quaternion.LookRotation(-way, Vector3.up)); DahoomShots.Save(cam, Path.Combine(outDir, name + ".png"), (int)(w * zoom), (int)(h * zoom)); cam.ResetAspect();
        }
        static Vector3 Right(float angle) => Quaternion.Euler(0, angle, 0) * Vector3.left;                        // to the right in the picture
        /// <summary>The window of one drawing.</summary>
        static void Flat(string name, Frame f) { float m = Px / f.size; Vector3 up = Quaternion.Euler(0, f.angle, 0) * Quaternion.Euler(-f.up, 0, 0) * Vector3.up; View(name, f.angle, f.up, Vector3.up * Eye + Right(f.angle) * ((f.w * 0.5f - f.x) * m) + up * ((f.y - f.h * 0.5f) * m - Eye), f.h * m, f.w, f.h); }
        /// <summary>One shoe alone like its two drawings in Footwear: from its outer side the length fills the pixels x0 to x1, from behind the heel stands in the middle at the scale sal_shoe.py read that drawing with. toes: where it points, in degrees; ground: the ground line of both drawings.</summary>
        static void Shoe(string name, float toes, int h, float x0, float x1, float ground, float ground2, params string[] meshes)
        {
            Freeze(meshes.Contains); var v = meshes.SelectMany(n => twins[n].sharedMesh.vertices.Select(twins[n].transform.TransformPoint)).ToArray(); Vector3 ahead = Quaternion.Euler(0, toes, 0) * Vector3.forward, across = Quaternion.Euler(0, toes, 0) * Vector3.right;
            float y = v.Min(p => p.y), lo = v.Min(p => Vector3.Dot(p, ahead)), len = v.Max(p => Vector3.Dot(p, ahead)) - lo; var heel = v.Where(p => Vector3.Dot(p, ahead) < lo + 0.05f * len).Select(p => Vector3.Dot(p, across)).ToArray(); Vector3 mid = across * ((heel.Min() + heel.Max()) * 0.5f);
            void Shot(string n, float angle, float along, float x, float w, float line, float px) => View(name + n, angle, 0, mid + ahead * along + Right(angle) * ((w * 0.5f - x) * px) + Vector3.up * (y + (line - h * 0.5f) * px), h * px, w, h);
            Shot("_profile", toes + (toes < 0 ? -90 : 90), toes < 0 ? lo + len : lo, x0, 1072, ground, len / (x1 - x0)); Shot("_heel", toes + 180, lo, 205, 464, ground2, 0.000631f);
        }

        public static void Run()
        {
            outDir = Arg("-out", "../Tests/salem2/engine"); Directory.CreateDirectory(outDir); zoom = F(Arg("-zoom", "2")); var parts = List("-parts", "turn,far,poses,shoes"); var views = List("-views", string.Join(" ", Views.Keys)); if (parts.Contains("setup")) ProjectSetup.Run(); cam = DahoomShots.Stage(); Actor(); Face(new string[0]); Pose("Neutral", 0); Freeze(n => true); Flat("warmup", Views["000"]);     // the first picture of a session still misses textures
            if (parts.Contains("turn")) { Freeze(Near); foreach (string v in views) Flat("turn_" + v, Views[v]); }
            if (parts.Contains("far")) { Freeze(Far); foreach (string v in views) Flat("far_" + v, Views[v]); }
            if (parts.Contains("poses") || parts.Contains("round"))
                foreach (string p in Arg("-poses", "Wave@0.08+Smile Celebrate@0.02+Happy+Open WaveBig@0.05+Smile Idle@0").Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries))
                {
                    var s = p.Split('+'); var c = s[0].Split('@'); Pose(c[0], c.Length > 1 ? F(c[1]) : 0); Face(s.Skip(1)); Freeze(Near); if (parts.Contains("poses")) Flat("pose_" + c[0], Poses.TryGetValue(c[0], out var f) ? f : Poses["Wave"]);
                    if (parts.Contains("round")) foreach (float a in new[] { 0f, 90f, 180f, 270f }) { View($"round_{c[0]}_{a:000}", a, 4, new Vector3(0, 0.98f, 0), 2.16f, 500, 600); View($"feet_{c[0]}_{a:000}", a, 8, new Vector3(0, 0.23f, 0.03f), 0.66f, 800, 450); }
                }
            Face(new string[0]); Pose("Neutral", 0); Freeze(Near);
            if (parts.Contains("shoes"))
            {
                foreach (var (n, a) in new[] { ("front", 0f), ("right", 90f), ("back", 180f), ("left", 270f), ("left_front", 315f) }) View("shoes_" + n, a, 8, new Vector3(0, 0.15f, 0.03f), 0.48f, 900, 450);
                Shoe("shoe_L", -18, 540, 88, 1037, 516, 514, "Salem_ShoeL", "Salem_LiftL"); Shoe("shoe_R", 18, 484, 80, 1022, 433, 432, "Salem_ShoeR");      // his feet point 18 degrees outwards
            }
            if (parts.Contains("faces"))
            {
                void Head(string n, float a = 0) => View("face_" + n, a, 4, new Vector3(0, 1.43f, 0), 0.68f, 400, 400);
                foreach (var (n, s) in new[] { ("base", ""), ("smile", "Smile"), ("happy", "Happy"), ("happyopen", "Happy+Open"), ("clap", "Happy+Smile:0.4+Open:0.75+BrowUp:0.2"), ("thumb", "Happy+Smile:0.5+Open:0.85+BrowUp:0.2"), ("blink", "Blink"), ("browup", "BrowUp") }) { Face(s.Split(new[] { '+' }, StringSplitOptions.RemoveEmptyEntries)); Freeze(Near); Head(n); if (n == "happyopen" || n == "smile") Head(n + "_045", 45); } Face(new string[0]); Freeze(Near);
                var e = twins["Salem_Eyes"].GetComponent<MeshRenderer>(); var still = e.sharedMaterial; foreach (var (n, x, y) in new[] { ("gaze_right", 1f, 0f), ("gaze_left", -1f, 0f), ("gaze_up", 0f, 1f), ("gaze_down", 0f, -1f) }) { var k = new Material(still); k.SetVector("_MainTex_ST", new Vector4(1, 1, SalemNpc.GazeSign * x * SalemNpc.GazeX, -y * SalemNpc.GazeY)); e.sharedMaterial = k; Head(n); } e.sharedMaterial = still;
            }
            Debug.Log($"[PC] salem shots done: {string.Join(",", parts)} in {outDir}");
        }
    }
}
