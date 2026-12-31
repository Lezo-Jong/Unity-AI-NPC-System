using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;

// Cost of one decision tick for N learned agents with Unity Sentis (CPU backend), as in MLBrain.Decide.
// separate: one Schedule + DownloadToArray per agent (what MLBrain does); batched: one [N,19] input.
public static class SentisBenchmark
{
    public static void Run()
    {
        string outPath = Environment.GetEnvironmentVariable("SENTIS_BENCH_OUT");
        string label = Environment.GetEnvironmentVariable("SENTIS_BENCH_LABEL");
        CultureInfo ci = CultureInfo.InvariantCulture;
        StringBuilder sb = new StringBuilder("label,processors,workers,model,mode,agents,ticks,median_ms,mean_ms,p99_ms,max_ms\n");
        UnityEngine.Random.InitState(0);
        foreach (string m in new[] { "player_ai", "mla_bc_dp" })
        {
            ModelAsset asset = AssetDatabase.LoadAssetAtPath<ModelAsset>("Assets/" + m + ".onnx");
            using (Worker worker = new Worker(ModelLoader.Load(asset), BackendType.CPU))
                foreach (int n in new[] { 1, 10, 50, 100, 200 })
                    foreach (bool batched in new[] { false, true })
                    {
                        int warm = 200, ticks = 1000;
                        double[] ms = new double[ticks];
                        Stopwatch sw = new Stopwatch();
                        float[][] one = Enumerable.Range(0, n).Select(_ => Sample()).ToArray();
                        for (int t = -warm; t < ticks; t++)
                        {
                            sw.Restart();
                            if (batched) Infer(worker, n, one.SelectMany(v => v).ToArray());
                            else for (int i = 0; i < n; i++) Infer(worker, 1, one[i]);
                            sw.Stop();
                            if (t >= 0) ms[t] = sw.Elapsed.TotalMilliseconds;
                        }
                        Array.Sort(ms);
                        sb.AppendLine(string.Join(",", label, SystemInfo.processorCount, Unity.Jobs.LowLevel.Unsafe.JobsUtility.JobWorkerCount, m,
                            batched ? "batched" : "separate", n, ticks, ms[ticks / 2].ToString("F4", ci), ms.Average().ToString("F4", ci),
                            ms[(int)(ticks * 0.99)].ToString("F4", ci), ms[ticks - 1].ToString("F4", ci)));
                    }
        }
        File.WriteAllText(outPath, sb.ToString());
        EditorApplication.Exit(0);
    }

    static void Infer(Worker w, int n, float[] x)
    {
        using (Tensor<float> input = new Tensor<float>(new TensorShape(n, 19), x))
        {
            w.Schedule(input);
            float[] y = (w.PeekOutput() as Tensor<float>).DownloadToArray();
            if (y.Length != n * 10) throw new Exception("output size " + y.Length);
        }
    }

    static float[] Sample()
    {
        float[] f = new float[19];
        for (int i = 0; i < 19; i++) f[i] = UnityEngine.Random.value;
        f[0] = UnityEngine.Random.Range(2.5f, 6f);
        return f;
    }
}
