using UnityEngine;

namespace MocapAdb
{
    [RequireComponent(typeof(Animator))]
    public class MocapClipPlayer : MonoBehaviour
    {
        public TextAsset clip;
        public bool playOnStart = true;
        public bool loop = true;
        public float speed = 1f;
        public bool applyRootMotion = true;
        public bool applyFace = true;

        MocapRig rig;
        MocapClipData data;
        float time;
        bool playing;

        public float Time { get => time; set => time = Mathf.Max(0f, value); }
        public bool IsPlaying => playing;

        void Start()
        {
            rig = new MocapRig(GetComponent<Animator>());
            if (clip != null) Load(clip.text);
            playing = playOnStart && data != null;
        }

        public void Load(string json)
        {
            data = MocapClipData.FromJson(json);
            time = 0f;
        }

        public void Play() { playing = data != null; }
        public void Stop() { playing = false; }

        void LateUpdate()
        {
            if (data == null || rig == null) return;
            if (playing)
            {
                time += UnityEngine.Time.deltaTime * speed;
                if (time > data.Duration)
                {
                    if (loop && data.Duration > 0f) time %= data.Duration;
                    else { time = data.Duration; playing = false; }
                }
            }
            data.Apply(rig, time, applyRootMotion, applyFace);
        }
    }
}
