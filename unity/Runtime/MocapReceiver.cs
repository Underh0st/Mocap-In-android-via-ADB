using System;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using UnityEngine;

namespace MocapAdb
{
    [RequireComponent(typeof(Animator))]
    public class MocapReceiver : MonoBehaviour
    {
        public int port = 39540;
        public bool applyRootMotion = true;
        [Range(0f, 0.95f)] public float extraSmoothing = 0f;
        [Tooltip("Minimum tracking quality (0-100) needed to apply a frame")]
        public float minQuality = 20f;
        [Tooltip("Drive blendshapes named after the 52 ARKit expressions")]
        public bool applyFace = true;

        static readonly Regex QuatRx = new Regex(@"""(\w+)"":\[(-?[0-9.eE+-]+),(-?[0-9.eE+-]+),(-?[0-9.eE+-]+),(-?[0-9.eE+-]+)\]");
        static readonly Regex RootRx = new Regex(@"""root"":\[(-?[0-9.eE+-]+),(-?[0-9.eE+-]+),(-?[0-9.eE+-]+)\]");
        static readonly Regex QRx = new Regex(@"""q"":(-?[0-9.eE+-]+)");
        static readonly Regex FaceRx = new Regex(@"""face"":\{([^}]*)\}");
        static readonly Regex PairRx = new Regex(@"""(\w+)"":(-?[0-9.eE+-]+)");

        MocapRig rig;
        UdpClient udp;
        Thread thread;
        volatile bool running;
        volatile string latest;

        static float F(string s) => float.Parse(s, CultureInfo.InvariantCulture);

        void Start()
        {
            rig = new MocapRig(GetComponent<Animator>());
            udp = new UdpClient(new IPEndPoint(IPAddress.Loopback, port));
            running = true;
            thread = new Thread(Receive) { IsBackground = true };
            thread.Start();
            Debug.Log($"[MoCap] {rig.BoneCount} bones bound, {rig.ShapeCount} blendshapes, listening on UDP {port}");
        }

        void Receive()
        {
            var ep = new IPEndPoint(IPAddress.Any, 0);
            while (running)
            {
                try
                {
                    var s = Encoding.UTF8.GetString(udp.Receive(ref ep));
                    if (s.Contains("\"type\":\"pose\"")) latest = s;
                }
                catch (SocketException) { }
                catch (ObjectDisposedException) { return; }
            }
        }

        void LateUpdate()
        {
            var msg = latest;
            if (msg == null || rig == null) return;
            var qm = QRx.Match(msg);
            if (qm.Success && F(qm.Groups[1].Value) < minQuality) return;
            float k = 1f - extraSmoothing;
            rig.BeginFrame();
            foreach (Match m in QuatRx.Matches(msg))
            {
                var q = new Quaternion(F(m.Groups[2].Value), F(m.Groups[3].Value), F(m.Groups[4].Value), F(m.Groups[5].Value));
                rig.SetBone(m.Groups[1].Value, q, k);
            }
            if (applyFace && rig.ShapeCount > 0)
            {
                var fm = FaceRx.Match(msg);
                if (fm.Success)
                    foreach (Match p in PairRx.Matches(fm.Groups[1].Value))
                        rig.SetShape(p.Groups[1].Value, F(p.Groups[2].Value));
            }
            if (applyRootMotion)
            {
                var r = RootRx.Match(msg);
                if (r.Success) rig.SetRoot(new Vector3(F(r.Groups[1].Value), F(r.Groups[2].Value), F(r.Groups[3].Value)));
            }
        }

        void OnDestroy()
        {
            running = false;
            udp?.Close();
        }
    }
}
