using System;
using UnityEngine;

namespace MocapAdb
{
    [Serializable]
    public class MocapClipData
    {
        public const string Format = "mocap-adb-clip";

        public string format;
        public int version;
        public float fps;
        public int frameCount;
        public string[] bones;
        public float[] root;
        public float[] rotations;
        public string[] faceNames;
        public float[] face;

        public float Duration => frameCount > 1 ? (frameCount - 1) / fps : 0f;
        public bool HasFace => faceNames != null && faceNames.Length > 0 && face != null &&
                               face.Length == faceNames.Length * frameCount;

        public static MocapClipData FromJson(string json)
        {
            var d = JsonUtility.FromJson<MocapClipData>(json);
            if (d == null || d.format != Format)
                throw new FormatException("Not a MoCap ADB clip (.mocap.json)");
            int b = d.bones?.Length ?? 0;
            if (d.frameCount < 1 || b == 0 || d.rotations == null || d.rotations.Length != d.frameCount * b * 4
                || d.root == null || d.root.Length != d.frameCount * 3)
                throw new FormatException("Corrupt MoCap ADB clip");
            if (d.fps <= 0f) d.fps = 30f;
            return d;
        }

        public Quaternion Rotation(int frame, int bone)
        {
            int i = (frame * bones.Length + bone) * 4;
            return new Quaternion(rotations[i], rotations[i + 1], rotations[i + 2], rotations[i + 3]);
        }

        public Vector3 Root(int frame)
        {
            int i = frame * 3;
            return new Vector3(root[i], root[i + 1], root[i + 2]);
        }

        public float Face(int frame, int shape) => face[frame * faceNames.Length + shape];

        public void Apply(MocapRig rig, float time, bool rootMotion = true, bool applyFace = true)
        {
            float x = Mathf.Clamp(time * fps, 0f, frameCount - 1);
            int a = Mathf.FloorToInt(x);
            int b = Mathf.Min(a + 1, frameCount - 1);
            float w = x - a;
            rig.BeginFrame();
            for (int j = 0; j < bones.Length; j++)
            {
                var qa = Rotation(a, j);
                var q = w > 0f ? Quaternion.Slerp(qa, Rotation(b, j), w) : qa;
                rig.SetBone(bones[j], q);
            }
            if (rootMotion) rig.SetRoot(Vector3.Lerp(Root(a), Root(b), w));
            if (applyFace && HasFace)
                for (int s = 0; s < faceNames.Length; s++)
                    rig.SetShape(faceNames[s], Mathf.Lerp(Face(a, s), Face(b, s), w));
        }
    }
}
