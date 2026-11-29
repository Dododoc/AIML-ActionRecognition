// MotionCompareCapture.cs  (copy into <UnityProject>/Assets/Editor/)
// Raw | Provided | Ours side by side on the course's humanoid character, rendered frame by frame to PNG.
// Reads the course CSV format (frame, landmark, x, y, z, visibility) written by scripts/a9_unity_export.py.
//
// Batch mode:
//   Unity.exe -batchmode -quit -projectPath <proj> -executeMethod MotionCompareCapture.Run
//             -clipDir <data/unity/CLIP> -outDir <frames dir> [-from 0] [-to 99999] [-w 1600] [-h 900] [-frame k]
// Editor menu: Tools > Motion Compare > Capture (asks for the clip folder).
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class MotionCompareCapture
{
    const string ModelPath = "Assets/Ch20_nonPBR.fbx";               // humanoid character of the course project
    static readonly string[] Methods = { "raw", "provided", "ours" };
    static readonly Color[] Colors = {
        new Color(0.60f, 0.64f, 0.69f),   // raw: grey   #9AA5B1
        new Color(0.94f, 0.54f, 0.14f),   // provided: orange #F08A24
        new Color(0.00f, 0.42f, 0.72f),   // ours: CAU blue #006CB8
    };
    const float Lane = 1.45f;             // metres between characters

    // limb bones aimed at BlazePose joint pairs, parents first
    static readonly (int a, int b, HumanBodyBones bone, HumanBodyBones child)[] Limbs = {
        (23, 25, HumanBodyBones.LeftUpperLeg,  HumanBodyBones.LeftLowerLeg),
        (25, 27, HumanBodyBones.LeftLowerLeg,  HumanBodyBones.LeftFoot),
        (27, 31, HumanBodyBones.LeftFoot,      HumanBodyBones.LeftToes),
        (24, 26, HumanBodyBones.RightUpperLeg, HumanBodyBones.RightLowerLeg),
        (26, 28, HumanBodyBones.RightLowerLeg, HumanBodyBones.RightFoot),
        (28, 32, HumanBodyBones.RightFoot,     HumanBodyBones.RightToes),
        (11, 13, HumanBodyBones.LeftUpperArm,  HumanBodyBones.LeftLowerArm),
        (13, 15, HumanBodyBones.LeftLowerArm,  HumanBodyBones.LeftHand),
        (12, 14, HumanBodyBones.RightUpperArm, HumanBodyBones.RightLowerArm),
        (14, 16, HumanBodyBones.RightLowerArm, HumanBodyBones.RightHand),
    };

    class Rig
    {
        public Animator anim;
        public Transform root, hips;
        public Dictionary<Transform, Quaternion> restLocal = new Dictionary<Transform, Quaternion>();
        public Quaternion restFrameInv;     // inverse of the pelvis frame in the rest pose
        public float legLength;
        public Transform T(HumanBodyBones b) => anim.GetBoneTransform(b);
    }

    // ------------------------------------------------------------------ data
    static List<Vector3[]> LoadCsv(string path)
    {
        var frames = new List<Vector3[]>();
        var ci = CultureInfo.InvariantCulture;
        foreach (var line in File.ReadLines(path))
        {
            if (line.Length == 0 || !char.IsDigit(line[0])) continue;      // header
            var v = line.Split(',');
            int f = int.Parse(v[0], ci), j = int.Parse(v[1], ci);
            while (frames.Count <= f) frames.Add(new Vector3[33]);
            // course convention (BlazeDataExtraction.ConvertBlazeToUnity): (-x, y, -z)
            frames[f][j] = new Vector3(-float.Parse(v[2], ci), float.Parse(v[3], ci), -float.Parse(v[4], ci));
        }
        return frames;
    }

    static Vector3 Mid(Vector3[] p, int a, int b) => (p[a] + p[b]) * 0.5f;

    static Quaternion PelvisFrame(Vector3 lHip, Vector3 rHip, Vector3 lSh, Vector3 rSh)
    {
        Vector3 right = rHip - lHip;
        Vector3 up = (lSh + rSh) * 0.5f - (lHip + rHip) * 0.5f;
        Vector3 fwd = Vector3.Cross(right, up);
        return Quaternion.LookRotation(fwd.normalized, up.normalized);
    }

    // ------------------------------------------------------------------ rig
    static Rig MakeRig(GameObject prefab, Color color, Vector3 pos)
    {
        var go = (GameObject)UnityEngine.Object.Instantiate(prefab);
        go.transform.position = pos;
        var rig = new Rig { root = go.transform, anim = go.GetComponentInChildren<Animator>() };
        rig.anim.enabled = false;                                         // we drive the bones ourselves
        rig.hips = rig.T(HumanBodyBones.Hips);
        foreach (var t in go.GetComponentsInChildren<Transform>()) rig.restLocal[t] = t.localRotation;

        var mat = new Material(Shader.Find("Standard")) { color = color };
        mat.SetFloat("_Glossiness", 0.35f);
        foreach (var r in go.GetComponentsInChildren<Renderer>())
        {
            var mats = new Material[r.sharedMaterials.Length];
            for (int i = 0; i < mats.Length; i++) mats[i] = mat;
            r.sharedMaterials = mats;
            r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On;
            if (r is SkinnedMeshRenderer smr)                            // batch mode has no player loop:
            {                                                            // re-skin on every Render()
                smr.forceMatrixRecalculationPerRender = true;
                smr.updateWhenOffscreen = true;
            }
        }
        rig.restFrameInv = Quaternion.Inverse(PelvisFrame(
            rig.T(HumanBodyBones.LeftUpperLeg).position, rig.T(HumanBodyBones.RightUpperLeg).position,
            rig.T(HumanBodyBones.LeftUpperArm).position, rig.T(HumanBodyBones.RightUpperArm).position));
        rig.legLength = Vector3.Distance(rig.T(HumanBodyBones.LeftUpperLeg).position, rig.T(HumanBodyBones.LeftLowerLeg).position)
                      + Vector3.Distance(rig.T(HumanBodyBones.LeftLowerLeg).position, rig.T(HumanBodyBones.LeftFoot).position);
        return rig;
    }

    static void Aim(Transform bone, Transform child, Vector3 target)
    {
        if (bone == null || child == null || target.sqrMagnitude < 1e-8f) return;
        Vector3 cur = child.position - bone.position;
        if (cur.sqrMagnitude < 1e-8f) return;
        bone.rotation = Quaternion.FromToRotation(cur, target) * bone.rotation;
        if (Debugging)
            Debug.Log($"[Aim] {bone.name}->{child.name} target {target.normalized:F2} got {(child.position - bone.position).normalized:F2}");
    }
    static bool Debugging = false;

    static void Pose(Rig rig, Vector3[] p, float k, Vector3 offset)
    {
        foreach (var kv in rig.restLocal) kv.Key.localRotation = kv.Value;   // no twist drift between frames
        Quaternion frame = PelvisFrame(p[23], p[24], p[11], p[12]);
        Quaternion restHipsWorld = rig.hips.rotation;                       // after reset = rest
        rig.hips.rotation = frame * rig.restFrameInv * restHipsWorld;
        rig.hips.position = Mid(p, 23, 24) * k + offset;
        // neck/head: shoulders -> ears
        Aim(rig.T(HumanBodyBones.Neck), rig.T(HumanBodyBones.Head), Mid(p, 7, 8) - Mid(p, 11, 12));
        foreach (var l in Limbs) Aim(rig.T(l.bone), rig.T(l.child), p[l.b] - p[l.a]);
    }

    // ------------------------------------------------------------------ scene
    static Texture2D GridTexture()
    {
        int n = 256;
        var tex = new Texture2D(n, n, TextureFormat.RGB24, true) { wrapMode = TextureWrapMode.Repeat, anisoLevel = 8 };
        var bg = new Color(0.86f, 0.88f, 0.90f); var line = new Color(0.68f, 0.72f, 0.77f);
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
                tex.SetPixel(x, y, (x < 3 || y < 3) ? line : bg);
        tex.Apply(true);
        return tex;
    }

    static Camera BuildScene()
    {
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Trilight;
        RenderSettings.ambientSkyColor = new Color(0.78f, 0.80f, 0.84f);
        RenderSettings.ambientEquatorColor = new Color(0.62f, 0.64f, 0.67f);
        RenderSettings.ambientGroundColor = new Color(0.40f, 0.41f, 0.43f);
        QualitySettings.shadows = ShadowQuality.All;
        QualitySettings.shadowResolution = ShadowResolution.VeryHigh;
        QualitySettings.shadowDistance = 25f;

        var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
        floor.transform.localScale = new Vector3(3, 1, 3);                   // 30 m x 30 m
        var fm = new Material(Shader.Find("Standard")) { mainTexture = GridTexture() };
        fm.mainTextureScale = new Vector2(60, 60);                           // 0.5 m grid
        fm.SetFloat("_Glossiness", 0.05f);
        floor.GetComponent<Renderer>().sharedMaterial = fm;

        var lg = new GameObject("Sun"); var sun = lg.AddComponent<Light>();
        sun.type = LightType.Directional; sun.intensity = 0.95f; sun.shadows = LightShadows.Soft;
        sun.shadowStrength = 0.75f;
        lg.transform.rotation = Quaternion.Euler(62f, 20f, 0f);              // high sun -> short shadow under the feet

        var cg = new GameObject("Camera"); var cam = cg.AddComponent<Camera>();
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = new Color(0.975f, 0.98f, 0.985f);
        cam.fieldOfView = 30f;
        cg.transform.position = new Vector3(0f, 1.45f, 6.9f);
        cg.transform.LookAt(new Vector3(0f, 0.86f, 0f));
        return cam;
    }

    // ------------------------------------------------------------------ main
    static string Arg(string name, string def)
    {
        var a = Environment.GetCommandLineArgs();
        for (int i = 0; i < a.Length - 1; i++) if (a[i] == name) return a[i + 1];
        return def;
    }

    public static void Run()
    {
        Capture(Arg("-clipDir", null), Arg("-outDir", null), int.Parse(Arg("-from", "0")),
                int.Parse(Arg("-to", "999999")), int.Parse(Arg("-w", "1600")), int.Parse(Arg("-h", "900")));
    }

    [MenuItem("Tools/Motion Compare/Capture")]
    static void MenuCapture()
    {
        string dir = EditorUtility.OpenFolderPanel("data/unity/<clip>", "", "");
        if (!string.IsNullOrEmpty(dir)) Capture(dir, Path.Combine(dir, "frames"), 0, 999999, 1600, 900);
    }

    static void Capture(string clipDir, string outDir, int from, int to, int W, int H)
    {
        if (clipDir == null || outDir == null) throw new ArgumentException("-clipDir and -outDir are required");
        Directory.CreateDirectory(outDir);
        var data = new List<List<Vector3[]>>();
        foreach (var m in Methods) data.Add(LoadCsv(Path.Combine(clipDir, m + ".csv")));
        int n = Math.Min(data[0].Count, Math.Min(data[1].Count, data[2].Count));
        to = Math.Min(to, n - 1);

        var cam = BuildScene();
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(ModelPath);
        if (prefab == null) throw new Exception("model not found: " + ModelPath);

        // one scale for all three: character leg length / data leg length (Ours, bone-normalised)
        var ours = data[2];
        var legs = new List<float>();
        for (int f = 0; f < n; f += 5)
            legs.Add(Vector3.Distance(ours[f][23], ours[f][25]) + Vector3.Distance(ours[f][25], ours[f][27]));
        legs.Sort();
        Vector3 start = Vector3.zero;                                       // Ours moves: centre its mean position in its lane
        for (int f = 0; f < n; f++) start += Mid(ours[f], 23, 24) / n;
        start.y = 0;

        var rigs = new Rig[3];
        var offs = new Vector3[3];
        for (int i = 0; i < 3; i++)
        {
            offs[i] = new Vector3(Lane * (1 - i), 0, 0);                    // screen order left->right: raw, provided, ours
            rigs[i] = MakeRig(prefab, Colors[i], offs[i]);
        }
        float k = rigs[0].legLength / legs[legs.Count / 2];
        offs[2] -= start * k;
        Debug.Log($"[MotionCompare] {clipDir}: {n} frames, scale {k:F3}, rendering {from}..{to}");

        var rt = new RenderTexture(W, H, 24) { antiAliasing = 8 };
        var tex = new Texture2D(W, H, TextureFormat.RGB24, false);
        cam.targetTexture = rt;
        for (int f = from; f <= to; f++)
        {
            Debugging = (f == from && Arg("-debug", "0") == "1");
            for (int i = 0; i < 3; i++) Pose(rigs[i], data[i][f], k, offs[i]);
            cam.Render();
            RenderTexture.active = rt;
            tex.ReadPixels(new Rect(0, 0, W, H), 0, 0);
            tex.Apply(false);
            File.WriteAllBytes(Path.Combine(outDir, $"f{f:D5}.png"), tex.EncodeToPNG());
        }
        RenderTexture.active = null;
        cam.targetTexture = null;
        Debug.Log($"[MotionCompare] wrote {to - from + 1} frames to {outDir}");
    }
}
