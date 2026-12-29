# BatteryLife SOH 迁移实验

将整个 soh_transfer 文件夹解压到 BatteryLife-main 根目录（与 models、layers 同级）。不覆盖官方代码。使用原 soh_maml 环境；先运行检查命令，若官方 layers 导入缺少依赖，再按报错安装对应库，不要覆盖 PyTorch。

在 Anaconda Prompt 中：

```
conda activate soh_maml
cd /d C:\Users\93676\Desktop\BatteryLife-main
python soh_transfer\run.py --stage check
python soh_transfer\run.py --model Dummy --stage scratch
python soh_transfer\run.py --model MLP --stage all --seed 42 --debug
python soh_transfer\run.py --stage pretrain
python soh_transfer\run.py --stage scratch
python soh_transfer\run.py --stage transfer
python soh_transfer\summary.py
```

config.json 中核对旧缓存路径和四个锂电路径。已有 NPZ 不包含在压缩包中。正式 split JSON 已打包，不重新划分。debug 源域每域至多 40 文件、训练 1 epoch，但钠电仍使用完整划分和测试集；输出独立存放。正式源域一次加载四域到内存，若 RAM 不足需改为磁盘缓存/分批读取，暂未实测。Transformer 800 时间步注意力显存较高，默认两阶段 batch=8，若 OOM 改为 4 或 2。网络参数是初始建议而非官方最佳参数。源域按旧脚本的电池分组 80% 划分，但仅 CSV；窗口抽样使用原加载器，源权重 seed42 供五个目标 seed 共用。各域按旧代码给出的独立容量尺度（NE 1.1、NCA/NCM 3500、NCM_NCA 2510）训练，而非旧 MAML 的 repo_last_domain 混用尺度；这些值须确认是合适的容量参考，不能直接声称真实 SOH。每个 epoch 顺序遍历四域的全部样本（域内 shuffle），不是 MAML 的等域采样。钠电使用旧代码的支持集 minmax、容量除以 1 Ah、SmoothL1、AdamW、cosine，固定最后 epoch，不根据测试集选模型。Dummy 是目标训练容量均值，无预训练/微调；默认不含 zero-shot。输出预测、global 与逐电池指标、五种子 mean/std/count（样本标准差）。正式训练总计 4 个源模型、45 个目标结果（40 次神经网络训练+5 次 Dummy）。

验证范围：源文件语法检查、上传 manifest 与划分一致性检查；未使用真实 NPZ、锂电 CSV 或本地 BatteryLife/GPU 运行模型。先检查再调试。任何模型结构适配均应在论文中披露。
