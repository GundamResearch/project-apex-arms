"""Render performance accounting from archived measurement records."""
from io_apex import *
from statistics import median
import math,re,platform
BASE=OUT/'release';CPU=OUT/'performance';BJ=OUT/'ecosystem/validation'
CP=OUT/'object/allocation/axis_choice/experience/dense/availability/angle320/equal'
def make():
    m=get(CPU/'machine.json');b=get(BJ/'benchmark.json');d=get(OUT/'bridge/device.json')['monitor']
    a={(r['backend'],r['panel']):r for r in readcsv(CPU/'times.csv')}
    assert m['simd'] and m['vector']['zmm_instructions']>0 and m['scalar']['zmm_instructions']==0
    cpu=b['cpu_single']['end_to_end'];team=b['cpu_team_s'];cold=b['cuda_full']['end_to_end'];hot=median(b['warmed_gpu_s'])
    assert b['gpu_identity']['census']['changed']==b['gpu_identity']['genes']['changed']==0
    x=get(CP/'all_sets.json');r=get(CP/'replay.json')
    rows=readcsv(BJ/'extinction.csv')
    fp=next(q for q in rows if q['target']=='sp' and q['guild']=='focal')
    alt=next(q for q in rows if q['target']=='rep' and q['guild']=='focal')
    both=get(OUT/'ecosystem/worlds/tracking/recurrence_gpu/verification.json')
    assert both['exceptions']==both['census']==both['flips']==0
    interval=get(OUT/'ecosystem/worlds/tracking/interval_gpu/verification.json')
    assert interval['exceptions']==interval['census']==interval['flips']==0
    assert all(interval[k]==interval['original_'+k] for k in ['paths','contacts','uncertain'])
    lines=[]
    def add(s=''):lines.append(s)
    add(f"""# PROJECT APEX · 计算与精度复核

Windows 11，{m['cpu']}，{m['physical']} 核 {m['logical']} 线程。系统可见内存 {m['ram']/1024**3:.2f} GiB。{m['gpu']}，运行时可见 {b['device']['memory_MiB']:,.0f} MiB，计算能力 12.0，{b['device']['sm']} 个流式多处理器。驱动 {m['driver']}，CUDA Runtime API 版本整数 {m['cuda']}，CuPy {m['cupy']}，Python {m['python'].split()[0]}。

## 三种不同负载

下列数字均为本机实测。模拟器、数据规模和并行度共同影响加速比。各组测试代表不同任务，不能混为一个项目级加速比。本项目没有测量整机能耗或相对其他显卡的速度。

### 一　数值种群网格

每组取三次墙钟中位数。先预热，GPU 计时包含重建输入、传入和取回结果，设备事件另计。二元食物为 320 条轨迹 × 768 步、3,456 个捕食者格和 16 个猎物格。连续食物谱为 256 条 × 512 步、3,456 和 88 格。表中两列加速比均以同组 CPU 单线程标量为 1。调用路径见 src/performance.py 与 src/native.py。

| 后端 | 二元秒 | 倍率 | 食物谱秒 | 倍率 | 食物谱最大对数质量差 |
|---|---:|---:|---:|---:|---:|""")
    for backend in ('scalar_1','avx_1','avx_8','avx_16','avx_24','avx_32','gpu64','gpu32'):
        p=a[backend,'binary'];q=a[backend,'spectrum']
        add(f"| {backend} | {float(p['median_s']):.6f} | {float(p['speedup']):.2f} | {float(q['median_s']):.6f} | {float(q['speedup']):.2f} | {float(q['worst_logmass']):.3g} |")
    add(f"""
CPU 扩展版核心函数的机器码中记录了 {m['vector']['zmm_instructions']} 条引用 ZMM 寄存器的指令，对照核心为 0。反汇编和动态执行计时相互补充。这里没有把静态计数当成运行时指令数。以 32 线程 AVX-512 为分母，食物谱 GPU FP64 的实际加速为 {float(q0(a,'avx_32'))/q0(a,'gpu64'):.2f} 倍，设备事件中位数 {float(a['gpu64','spectrum']['resident_median_s']):.6f} 秒。

### 二　四类群共同演化

48 条匹配历史 × 264 次更新，八个地区，每位捕食者每步 24 个候选机会。初次 CPU 单线程含初始化、准备和结果取回，8 线程为线程池墙钟。初次 GPU 在同一进程内运行，部分主机缓存已存在。后续 GPU 的分母为五次重复的中位数。没有将全部数据准备、下载、作图或前次编译算进模拟时间。

| 后端 | 墙钟秒 | 相对 CPU 单线程 | 相对 8 线程 |
|---|---:|---:|---:|
| CPU FP64 单线程 | {cpu:.5f} | 1.00 | — |
| CPU FP64 8 线程 | {team:.5f} | {cpu/team:.2f} | 1.00 |
| CUDA FP64 初次 | {cold:.5f} | {cpu/cold:.2f} | {team/cold:.2f} |
| CUDA FP64 预热后 | {hot:.5f} | {cpu/hot:.2f} | {team/hot:.2f} |

初次 CUDA 记录初始化 {b['cuda_full']['init']:.6f} 秒、准备 {b['cuda_full']['prepare']:.6f} 秒、运算和输出 {b['cuda_full']['run_get']:.6f} 秒，结果 {b['cuda_full']['results_bytes']:,} 字节。CPU 与 GPU 的分区种群计数和最终性状数组逐项一致。快照最大归一化差 {b['gpu_identity']['snapshot']['scaled']:.3g}，以 max(1, |参考值|) 为分母。另有 896 条历史由独立 CPU 驱动、同一套公式从外生输入重跑。结果见 results/release/world_cpu.csv。

### 三　有限选择表

CP2h–i 共 {x['conditions']} 种条件 × {x['sets']:,} 个等宽取样子集，逐项比较 {x['decisions']:,} 个整数答案。两实现差 {r['max_error']}，额外 {x['fp64_pairs']:,} 项 FP64 比对最大差 {x['fp64_max_error']}。代表设置计时的单线程标量 {r['median']['scalar']:.6f} 秒，单线程向量 {r['median']['vector']:.6f} 秒，{r['threads']} 线程向量 {r['median']['parallel']:.6f} 秒，CUDA {r['median']['cuda']:.6f} 秒。该项 CPU 并行更快。计时存在其他任务竞争，所用算法的准备和剪枝成本不同。

## 何时不能用单精度

同键 4,096 条群落历史，FP64 失去目标类群 {fp['reference']} 条，FP32 为 {fp['other']} 条。尽管相差只有 3 条，具体哪一条灭绝有 {fp['mismatch']} 条不一致。仅有 {fp['all_censuses_match']} 条在记录的种群快照上完全匹配。另换随机流的 FP64 为 {alt['other']} 条灭绝，逐键不同 {alt['mismatch']}。这项对照说明重现单条历史与重现总体分布需要分开验收。核心生态推断保留双精度。质量、灭绝和距离统计分别在 distributions.csv、extinction.csv 与 membership.csv 内。

## 实际轨迹、资源和边界

动态追逐 recurrence 回放 {both['n']:,} 条模拟、{both['paths']:,} 次路径求解，CUDA 对照 CPU 终点计数差 {both['census']}，延续判断翻转 {both['flips']}，最大相对差 {both['max_relative']:.3g}。双方共用同一阈值约定。进一步的高精度接触界限检验找到了少数能改变终点的边缘事件。双后端一致并不能消除这种模型误差。

另外，采用区间判据的 CM4x 独立设备回放覆盖 {interval['n']:,} 条历史和 {interval['paths']:,} 次路径求解。共 {interval['contacts']:,} 次接触判定为真、{interval['uncertain']:,} 次标为待判。与原运行相比，逐次汇总的路径、接触及待判总量一致，计数差 {interval['census']}，延续翻转 {interval['flips']}，最大相对差 {interval['max_relative']:.3g}。该次回放墙钟 {interval['elapsed']:.2f} 秒，核计时 {interval['kernel']:.2f} 秒，数组 {interval['gpu_bytes']/1024**3:.2f} GiB。两个批次采用不同数值判据，不能相加作为新的独立样本。

独立长批次 bridge 采样 {d['samples']} 次，持续 {d['wall_s']:.2f} 秒。GPU 利用率均值 {d['util']['mean']:.2f}%，中位数 {d['util']['q50']:.0f}%。整卡功耗均值 {d['watt']['mean']:.1f} W、峰值 {d['watt']['max']:.1f} W，显存均值 {d['used_MiB']['mean']:.1f} MiB、峰值 {d['used_MiB']['max']:.1f} MiB，最高 {d['degC']['max']:.0f} °C。整机 CPU 负载均值 {d['host_pct']['mean']:.1f}%，本进程驻留内存峰值 {d['process_MiB']['max']:.1f} MiB。这些整卡、整机数值包括同期活动。未调压或超频。不同批次墙钟互相重叠，不可相加当作总历时。

## 原始证据

- results/performance/ 下的 machine.json、times.csv、telemetry.csv 提供 CPU 信息、反汇编与重复时间。
- results/ecosystem/validation/ 下的 benchmark.json、benchmark_device.csv、extinction.csv、distributions.csv 是四类群实测。原 JSON 中 warm_ratio_serial 使用纯 CPU 循环分子，本文表格另用相同的 CPU 总墙钟，避免混淆。
- results/bridge/device.json 和同目录逐样本日志提供资源曲线。
- results/object/allocation/axis_choice/experience/dense/availability/angle320/equal/ 下的 all_sets.json、replay.json、replay.csv 提供有限选择表计时。
- results/ecosystem/worlds/tracking/recurrence_gpu/verification.json 、同层 interval_gpu/verification.json 和相邻批次记录保留跨设备复核。早期部分日志字段 gpu_s 表示核心循环耗时，请按实现标签判断硬件。

## English abstract

The 48-history FP64 benchmark took {cpu:.3f} s on one CPU thread, {team:.3f} s on eight and {cold:.3f} s for the first GPU call. The median of five warm CUDA calls was {hot:.3f} s. The first-call gain over eight threads was {team/cold:.2f}× on this workload. End counts and final inherited coordinates matched. In the 4,096-history precision check, the identity of the lost lineage histories disagreed in {fp['mismatch']} cases despite a difference of only three losses in aggregate. For a small combinatorial task, twelve CPU workers beat the GPU. In a separate interval-based replay, {interval['n']:,} histories and {interval['paths']:,} path solves produced zero changes to counts or endpoint presence, with a maximum relative difference of {interval['max_relative']:.3g}. Power and memory figures are device-wide, sampled with other work present.
""")
    (ROOT/'硬件性能报告.md').write_text('\n'.join(lines),encoding='utf-8-sig')
def q0(a,backend):return float(a[backend,'spectrum']['median_s'])
def runs():
    records=[]
    for i in [517,531,545,559,573,587,581]:
        log=Path(os.environ['APEX_WORK'])/'logs'/f'World_{i}.log'
        if not log.exists():
            a=readcsv(BASE/'world_cpu.csv');assert len(a)==7
            return
        s=log.read_text(encoding='utf-8-sig')
        n=int(re.search('checked [0-9]+ ([0-9]+) of 128',s)[1])
        t=re.search('PASS 33792 updates . max scaled adult residual ([0-9.e+-]+) ledger ([0-9.e+-]+) . loop ([0-9.]+) s . wall ([0-9.]+) s',s)
        assert t
        records.append(dict(cell=i,trials=128,present=n,updates=33792,max_scaled_rounded=t[1],ledger=t[2],loop_s=t[3],wall_s=t[4]))
    dump(BASE/'world_cpu.csv',records)
if __name__=='__main__':runs();make()
