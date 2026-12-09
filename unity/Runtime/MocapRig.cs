using System;
using System.Collections.Generic;
using System.Text.RegularExpressions;
using UnityEngine;

namespace MocapAdb
{
    public class MocapRig
    {
        struct Def { public string canon; public HumanBodyBones bone; public string tail; }

        static Def[] _defs;
        static Def[] Defs => _defs ??= BuildDefs();

        static Def[] BuildDefs()
        {
            var list = new List<Def>(Body);
            string[] canon = { "Thumb", "Index", "Middle", "Ring", "Pinky" };
            string[] unity = { "Thumb", "Index", "Middle", "Ring", "Little" };
            string[] seg = { "Proximal", "Intermediate", "Distal" };
            foreach (var side in new[] { "Left", "Right" })
                for (int f = 0; f < 5; f++)
                    for (int i = 0; i < 3; i++)
                        list.Add(D($"{side}Hand{canon[f]}{i + 1}",
                            (HumanBodyBones)Enum.Parse(typeof(HumanBodyBones), side + unity[f] + seg[i]),
                            $"{side}Hand{canon[f]}{i + 2}"));
            return list.ToArray();
        }

        static readonly Def[] Body =
        {
            D("Hips", HumanBodyBones.Hips, "Spine"), D("Spine", HumanBodyBones.Spine, "Spine1"),
            D("Spine1", HumanBodyBones.Chest, "Neck"), D("Neck", HumanBodyBones.Neck, "Head"),
            D("Head", HumanBodyBones.Head, "HeadTop"),
            D("LeftShoulder", HumanBodyBones.LeftShoulder, "LeftArm"),
            D("LeftArm", HumanBodyBones.LeftUpperArm, "LeftForeArm"),
            D("LeftForeArm", HumanBodyBones.LeftLowerArm, "LeftHand"),
            D("LeftHand", HumanBodyBones.LeftHand, "LeftHandEnd"),
            D("RightShoulder", HumanBodyBones.RightShoulder, "RightArm"),
            D("RightArm", HumanBodyBones.RightUpperArm, "RightForeArm"),
            D("RightForeArm", HumanBodyBones.RightLowerArm, "RightHand"),
            D("RightHand", HumanBodyBones.RightHand, "RightHandEnd"),
            D("LeftUpLeg", HumanBodyBones.LeftUpperLeg, "LeftLeg"),
            D("LeftLeg", HumanBodyBones.LeftLowerLeg, "LeftFoot"),
            D("LeftFoot", HumanBodyBones.LeftFoot, "LeftToeBase"),
            D("LeftToeBase", HumanBodyBones.LeftToes, "LeftToeEnd"),
            D("RightUpLeg", HumanBodyBones.RightUpperLeg, "RightLeg"),
            D("RightLeg", HumanBodyBones.RightLowerLeg, "RightFoot"),
            D("RightFoot", HumanBodyBones.RightFoot, "RightToeBase"),
            D("RightToeBase", HumanBodyBones.RightToes, "RightToeEnd"),
        };

        static Def D(string c, HumanBodyBones b, string t) => new Def { canon = c, bone = b, tail = t };

        static readonly Dictionary<string, Vector3> Rest = BuildRest();

        static Dictionary<string, Vector3> BuildRest()
        {
            var r = new Dictionary<string, Vector3>
            {
                { "Hips", new Vector3(0, 1f, 0) }, { "Spine", new Vector3(0, 1.1f, 0) },
                { "Spine1", new Vector3(0, 1.3f, 0) }, { "Neck", new Vector3(0, 1.5f, 0) },
                { "Head", new Vector3(0, 1.6f, 0) }, { "HeadTop", new Vector3(0, 1.78f, 0) },
                { "LeftShoulder", new Vector3(.03f, 1.45f, 0) }, { "LeftArm", new Vector3(.18f, 1.45f, 0) },
                { "LeftForeArm", new Vector3(.46f, 1.45f, 0) }, { "LeftHand", new Vector3(.72f, 1.45f, 0) },
                { "LeftHandEnd", new Vector3(.82f, 1.45f, 0) }, { "LeftUpLeg", new Vector3(.1f, .95f, 0) },
                { "LeftLeg", new Vector3(.1f, .52f, 0) }, { "LeftFoot", new Vector3(.1f, .08f, 0) },
                { "LeftToeBase", new Vector3(.1f, .01f, .13f) }, { "LeftToeEnd", new Vector3(.1f, .01f, .2f) },
            };
            var w = new Vector3(.72f, 1.45f, 0);
            var fingers = new (string f, Vector3 b, float[] l)[]
            {
                ("Index", new Vector3(.095f, 0, .030f), new[] { .040f, .025f, .020f }),
                ("Middle", new Vector3(.097f, 0, .008f), new[] { .045f, .028f, .022f }),
                ("Ring", new Vector3(.092f, 0, -.013f), new[] { .042f, .027f, .021f }),
                ("Pinky", new Vector3(.085f, 0, -.032f), new[] { .032f, .020f, .018f }),
            };
            foreach (var (f, b, l) in fingers)
            {
                var p = w + b;
                r[$"LeftHand{f}1"] = p;
                for (int i = 0; i < 3; i++) { p += new Vector3(l[i], 0, 0); r[$"LeftHand{f}{i + 2}"] = p; }
            }
            var d = new Vector3(.7f, -.15f, .7f).normalized;
            var t = w + new Vector3(.022f, -.008f, .022f);
            r["LeftHandThumb1"] = t;
            float[] tl = { .040f, .032f, .026f };
            for (int i = 0; i < 3; i++) { t += d * tl[i]; r[$"LeftHandThumb{i + 2}"] = t; }
            foreach (var k in new List<string>(r.Keys))
                if (k.StartsWith("Left"))
                {
                    var v = r[k];
                    r["Right" + k.Substring(4)] = new Vector3(-v.x, v.y, v.z);
                }
            return r;
        }

        public static Vector3 ToUnity(Vector3 v) => new Vector3(-v.x, v.y, v.z);
        public static Quaternion ToUnity(Quaternion q) => new Quaternion(q.x, -q.y, -q.z, q.w);
        public static Vector3 RestHips => Rest["Hips"];

        class Bound { public Transform t; public Quaternion restWorld; public Quaternion corr; }

        readonly Dictionary<string, Bound> bound = new Dictionary<string, Bound>();
        readonly Dictionary<string, List<(SkinnedMeshRenderer r, int i)>> shapes =
            new Dictionary<string, List<(SkinnedMeshRenderer, int)>>();
        readonly Transform hips;
        readonly Vector3 hipsRestWorld;
        readonly float hipsScale = 1f;
        readonly Quaternion r0;
        readonly Transform midSpine;
        readonly Quaternion midSpineRestWorld;
        Quaternion spineDelta = Quaternion.identity;
        bool haveSpine;

        public Animator Animator { get; }
        public bool IsHumanoid { get; }
        public Transform Hips => hips;
        public Transform MidSpine => midSpine;
        public int BoneCount => bound.Count;
        public int ShapeCount => shapes.Count;
        public IEnumerable<Transform> Bones { get { foreach (var b in bound.Values) yield return b.t; } }
        public IEnumerable<string> ShapeKeys => shapes.Keys;

        public MocapRig(Animator animator)
        {
            Animator = animator;
            var root = animator.transform;
            r0 = root.rotation;
            IsHumanoid = animator.avatar != null && animator.avatar.isHuman;
            Dictionary<string, Transform> byName = null;
            if (!IsHumanoid)
            {
                byName = new Dictionary<string, Transform>();
                foreach (var t in root.GetComponentsInChildren<Transform>(true))
                {
                    var key = NameKey(t.name);
                    if (!byName.ContainsKey(key)) byName[key] = t;
                }
            }
            Transform Find(HumanBodyBones bone, string canon)
            {
                if (IsHumanoid) return animator.GetBoneTransform(bone);
                return byName.TryGetValue(NameKey(canon), out var t) ? t : null;
            }
            foreach (var d in Defs)
            {
                var t = Find(d.bone, d.canon);
                if (d.canon == "Spine1")
                {
                    var upper = Find(HumanBodyBones.UpperChest, "Spine2");
                    if (upper != null) { midSpine = t; t = upper; }
                }
                if (t == null) continue;
                bound[d.canon] = new Bound { t = t, restWorld = t.rotation, corr = Quaternion.identity };
            }
            if (midSpine != null) midSpineRestWorld = midSpine.rotation;
            foreach (var d in Defs)
            {
                if (!bound.TryGetValue(d.canon, out var b)) continue;
                Vector3 tailPos;
                if (bound.TryGetValue(d.tail, out var tb)) tailPos = tb.t.position;
                else if (!ChildrenCenter(b.t, out tailPos))
                {
                    if (b.t.parent == null) continue;
                    tailPos = 2f * b.t.position - b.t.parent.position;
                }
                var restDir = (tailPos - b.t.position).normalized;
                var canonDir = r0 * ToUnity(Rest[d.tail] - Rest[d.canon]).normalized;
                if (restDir.sqrMagnitude > 1e-8f) b.corr = Quaternion.FromToRotation(restDir, canonDir);
            }
            foreach (var smr in animator.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                var m = smr.sharedMesh;
                if (m == null) continue;
                for (int i = 0; i < m.blendShapeCount; i++)
                {
                    var k = ShapeNorm(m.GetBlendShapeName(i));
                    if (!shapes.TryGetValue(k, out var l)) shapes[k] = l = new List<(SkinnedMeshRenderer, int)>();
                    l.Add((smr, i));
                }
            }
            if (bound.TryGetValue("Hips", out var h))
            {
                hips = h.t;
                hipsRestWorld = hips.position;
                hipsScale = Mathf.Max(0.1f, hipsRestWorld.y - root.position.y);
            }
        }

        static bool ChildrenCenter(Transform t, out Vector3 c)
        {
            c = Vector3.zero;
            int n = 0;
            for (int i = 0; i < t.childCount; i++)
            {
                var ch = t.GetChild(i);
                if (ch.name.ToLowerInvariant().Contains("thumb")) continue;
                c += ch.position;
                n++;
            }
            if (n == 0 && t.childCount > 0) { c = t.GetChild(0).position; n = 1; }
            if (n == 0) return false;
            c /= n;
            return true;
        }

        static string NameKey(string n)
        {
            int k = n.LastIndexOfAny(new[] { ':', '|' });
            if (k >= 0) n = n.Substring(k + 1);
            return Regex.Replace(n.ToLowerInvariant(), @"[_\s.\-]", "");
        }

        public static string ShapeNorm(string n)
        {
            n = n.ToLowerInvariant();
            int k = n.LastIndexOfAny(new[] { '.', ':', '|' });
            if (k >= 0) n = n.Substring(k + 1);
            n = Regex.Replace(n, @"^(arkit|bs|blendshape\d*)_?", "");
            return Regex.Replace(n, @"[_\s-]", "");
        }

        public void BeginFrame()
        {
            haveSpine = false;
        }

        public bool SetBone(string canon, Quaternion q, float blend = 1f)
        {
            if (!bound.TryGetValue(canon, out var b)) return false;
            var delta = (r0 * ToUnity(q) * Quaternion.Inverse(r0)) * b.corr;
            if (canon == "Spine") { spineDelta = delta; haveSpine = true; }
            else if (canon == "Spine1" && midSpine != null && haveSpine)
            {
                var mid = Quaternion.Slerp(spineDelta, delta, 0.5f) * midSpineRestWorld;
                midSpine.rotation = blend >= 1f ? mid : Quaternion.Slerp(midSpine.rotation, mid, blend);
            }
            var target = delta * b.restWorld;
            b.t.rotation = blend >= 1f ? target : Quaternion.Slerp(b.t.rotation, target, blend);
            return true;
        }

        public void SetRoot(Vector3 canonRoot)
        {
            if (hips == null) return;
            hips.position = hipsRestWorld + r0 * (ToUnity(canonRoot - Rest["Hips"]) * hipsScale);
        }

        public void ResetRoot()
        {
            if (hips != null) hips.position = hipsRestWorld;
        }

        public bool TryGetShapes(string name, out List<(SkinnedMeshRenderer r, int i)> list) =>
            shapes.TryGetValue(ShapeNorm(name), out list);

        public void SetShape(string name, float value)
        {
            if (!shapes.TryGetValue(ShapeNorm(name), out var list)) return;
            foreach (var (r, i) in list) r.SetBlendShapeWeight(i, 100f * value);
        }
    }
}
