using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace MocapAdb.Editor
{
    public class MocapClipImporter : EditorWindow
    {
        TextAsset clipJson;
        Animator target;
        bool rootMotion = true;
        bool face = true;
        bool loop;

        [MenuItem("Tools/MoCap ADB/Bake Clip to Animation")]
        static void Open() => GetWindow<MocapClipImporter>("MoCap ADB");

        void OnGUI()
        {
            EditorGUILayout.LabelField("Clip (.mocap.json)", EditorStyles.boldLabel);
            clipJson = (TextAsset)EditorGUILayout.ObjectField(clipJson, typeof(TextAsset), false);
            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Character in the scene", EditorStyles.boldLabel);
            target = (Animator)EditorGUILayout.ObjectField(target, typeof(Animator), true);
            if (target == null && Selection.activeGameObject != null)
            {
                var a = Selection.activeGameObject.GetComponentInParent<Animator>();
                if (a != null && GUILayout.Button($"Use selection: {a.name}")) target = a;
            }
            EditorGUILayout.Space();
            rootMotion = EditorGUILayout.Toggle("Root motion", rootMotion);
            face = EditorGUILayout.Toggle("Facial blendshapes", face);
            loop = EditorGUILayout.Toggle("Loop", loop);
            if (target != null)
            {
                bool human = target.avatar != null && target.avatar.isHuman;
                EditorGUILayout.HelpBox(human
                        ? "Humanoid avatar: the clip will be saved as muscle curves and can be retargeted to any humanoid."
                        : "Generic rig: the clip will be saved as transform curves for this hierarchy.",
                    MessageType.Info);
            }
            GUI.enabled = clipJson != null && target != null;
            if (GUILayout.Button("Bake .anim", GUILayout.Height(28)))
            {
                var path = EditorUtility.SaveFilePanelInProject("Save animation", clipJson.name.Replace(".mocap", ""),
                    "anim", "Where to save the baked clip");
                if (!string.IsNullOrEmpty(path))
                {
                    try
                    {
                        var data = MocapClipData.FromJson(clipJson.text);
                        var clip = Bake(data, target, rootMotion, face, loop, path);
                        EditorGUIUtility.PingObject(clip);
                    }
                    catch (Exception e)
                    {
                        EditorUtility.DisplayDialog("MoCap ADB", e.Message, "OK");
                        Debug.LogException(e);
                    }
                }
            }
            GUI.enabled = true;
        }

        static string MuscleProperty(string muscle)
        {
            foreach (var side in new[] { "Left", "Right" })
                foreach (var finger in new[] { "Thumb", "Index", "Middle", "Ring", "Little" })
                {
                    var prefix = $"{side} {finger} ";
                    if (muscle.StartsWith(prefix)) return $"{side}Hand.{finger}.{muscle.Substring(prefix.Length)}";
                }
            return muscle;
        }

        static AnimationCurve[] Curves(int n)
        {
            var c = new AnimationCurve[n];
            for (int i = 0; i < n; i++) c[i] = new AnimationCurve();
            return c;
        }

        public static AnimationClip Bake(MocapClipData data, Animator target, bool rootMotion, bool face, bool loop,
            string assetPath = null)
        {
            var root = target.transform;
            var snapshot = root.GetComponentsInChildren<Transform>(true)
                .Select(t => (t, t.localPosition, t.localRotation, t.localScale)).ToArray();
            var shapeSnapshot = root.GetComponentsInChildren<SkinnedMeshRenderer>(true)
                .Where(r => r.sharedMesh != null)
                .Select(r => (r, Enumerable.Range(0, r.sharedMesh.blendShapeCount).Select(r.GetBlendShapeWeight).ToArray()))
                .ToArray();
            var clip = new AnimationClip { frameRate = data.fps, name = Path.GetFileNameWithoutExtension(assetPath ?? "mocap") };
            try
            {
                var rig = new MocapRig(target);
                bool human = target.avatar != null && target.avatar.isHuman;
                if (human) BakeHumanoid(data, target, rig, rootMotion, clip);
                else BakeGeneric(data, target, rig, rootMotion, clip);
                if (face && data.HasFace) BakeFace(data, rig, root, clip);
                var settings = AnimationUtility.GetAnimationClipSettings(clip);
                settings.loopTime = loop;
                AnimationUtility.SetAnimationClipSettings(clip, settings);
            }
            finally
            {
                foreach (var (t, p, r, s) in snapshot)
                {
                    if (t == null) continue;
                    t.localPosition = p;
                    t.localRotation = r;
                    t.localScale = s;
                }
                foreach (var (r, w) in shapeSnapshot)
                    for (int i = 0; i < w.Length; i++) r.SetBlendShapeWeight(i, w[i]);
            }
            if (!string.IsNullOrEmpty(assetPath))
            {
                var existing = AssetDatabase.LoadAssetAtPath<AnimationClip>(assetPath);
                if (existing != null)
                {
                    EditorUtility.CopySerialized(clip, existing);
                    clip = existing;
                }
                else AssetDatabase.CreateAsset(clip, assetPath);
                AssetDatabase.SaveAssets();
            }
            return clip;
        }

        static void BakeHumanoid(MocapClipData data, Animator target, MocapRig rig, bool rootMotion, AnimationClip clip)
        {
            using (var handler = new HumanPoseHandler(target.avatar, target.transform))
            {
                var pose = new HumanPose();
                int mc = HumanTrait.MuscleCount;
                var muscles = Curves(mc);
                var rootT = Curves(3);
                var rootQ = Curves(4);
                for (int f = 0; f < data.frameCount; f++)
                {
                    float t = f / data.fps;
                    data.Apply(rig, t, rootMotion, false);
                    handler.GetHumanPose(ref pose);
                    for (int i = 0; i < mc; i++) muscles[i].AddKey(new Keyframe(t, pose.muscles[i]));
                    for (int i = 0; i < 3; i++) rootT[i].AddKey(new Keyframe(t, pose.bodyPosition[i]));
                    var q = pose.bodyRotation;
                    rootQ[0].AddKey(t, q.x);
                    rootQ[1].AddKey(t, q.y);
                    rootQ[2].AddKey(t, q.z);
                    rootQ[3].AddKey(t, q.w);
                }
                for (int i = 0; i < mc; i++)
                    clip.SetCurve("", typeof(Animator), MuscleProperty(HumanTrait.MuscleName[i]), muscles[i]);
                string[] axes = { "x", "y", "z", "w" };
                for (int i = 0; i < 4; i++) clip.SetCurve("", typeof(Animator), "RootQ." + axes[i], rootQ[i]);
                for (int i = 0; i < 3; i++) clip.SetCurve("", typeof(Animator), "RootT." + axes[i], rootT[i]);
                float k = RootScale(data, target, rig, rootMotion, clip);
                if (Mathf.Abs(k - 1f) > 0.2f)
                {
                    for (int i = 0; i < 3; i++)
                    {
                        var keys = rootT[i].keys;
                        for (int j = 0; j < keys.Length; j++) keys[j].value *= k;
                        rootT[i].keys = keys;
                        clip.SetCurve("", typeof(Animator), "RootT." + axes[i], rootT[i]);
                    }
                }
            }
        }

        static float RootScale(MocapClipData data, Animator target, MocapRig rig, bool rootMotion, AnimationClip clip)
        {
            if (rig.Hips == null || AnimationMode.InAnimationMode()) return 1f;
            var root = target.transform;
            var saved = root.GetComponentsInChildren<Transform>(true)
                .Select(t => (t, t.localPosition, t.localRotation)).ToArray();
            float t0 = (data.frameCount / 2) / data.fps;
            data.Apply(rig, t0, rootMotion, false);
            var direct = rig.Hips.position - root.position;
            foreach (var (t, p, r) in saved) { t.localPosition = p; t.localRotation = r; }
            Vector3 sampled;
            AnimationMode.StartAnimationMode();
            try
            {
                AnimationMode.BeginSampling();
                AnimationMode.SampleAnimationClip(target.gameObject, clip, t0);
                AnimationMode.EndSampling();
                sampled = rig.Hips.position - root.position;
            }
            finally
            {
                AnimationMode.StopAnimationMode();
            }
            float m = sampled.magnitude;
            return m > 1e-5f && float.IsFinite(direct.magnitude / m) ? direct.magnitude / m : 1f;
        }

        static void BakeGeneric(MocapClipData data, Animator target, MocapRig rig, bool rootMotion, AnimationClip clip)
        {
            var root = target.transform;
            var bones = new List<Transform>(rig.Bones);
            if (rig.MidSpine != null && !bones.Contains(rig.MidSpine)) bones.Add(rig.MidSpine);
            var rot = bones.ToDictionary(b => b, b => Curves(4));
            var pos = Curves(3);
            for (int f = 0; f < data.frameCount; f++)
            {
                float t = f / data.fps;
                data.Apply(rig, t, rootMotion, false);
                foreach (var b in bones)
                {
                    var q = b.localRotation;
                    var c = rot[b];
                    c[0].AddKey(t, q.x);
                    c[1].AddKey(t, q.y);
                    c[2].AddKey(t, q.z);
                    c[3].AddKey(t, q.w);
                }
                if (rig.Hips != null)
                {
                    var p = rig.Hips.localPosition;
                    pos[0].AddKey(t, p.x);
                    pos[1].AddKey(t, p.y);
                    pos[2].AddKey(t, p.z);
                }
            }
            string[] axes = { "x", "y", "z", "w" };
            foreach (var b in bones)
            {
                var path = AnimationUtility.CalculateTransformPath(b, root);
                for (int i = 0; i < 4; i++) clip.SetCurve(path, typeof(Transform), "localRotation." + axes[i], rot[b][i]);
            }
            if (rig.Hips != null && rootMotion)
            {
                var path = AnimationUtility.CalculateTransformPath(rig.Hips, root);
                for (int i = 0; i < 3; i++) clip.SetCurve(path, typeof(Transform), "localPosition." + axes[i], pos[i]);
            }
            clip.EnsureQuaternionContinuity();
        }

        static void BakeFace(MocapClipData data, MocapRig rig, Transform root, AnimationClip clip)
        {
            for (int s = 0; s < data.faceNames.Length; s++)
            {
                if (!rig.TryGetShapes(data.faceNames[s], out var targets)) continue;
                var curve = new AnimationCurve();
                for (int f = 0; f < data.frameCount; f++) curve.AddKey(f / data.fps, 100f * data.Face(f, s));
                foreach (var (r, i) in targets)
                {
                    var path = AnimationUtility.CalculateTransformPath(r.transform, root);
                    clip.SetCurve(path, typeof(SkinnedMeshRenderer), "blendShape." + r.sharedMesh.GetBlendShapeName(i), curve);
                }
            }
        }
    }
}
