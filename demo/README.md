# 脉搏波生理指标估计

本目录是课程小组演示用的本地程序，依据论文 Pulse-PPG（UbiComp / IMWUT 2025）的预训练网络，对一段脉搏波估计心率、收缩压和舒张压。演示时上传 csv，页面画出波形并给出三个估计值。

> **仓库版补充（2026-12）**
>
> - 本目录已随主仓库整理：`requirements.txt` 列出了依赖；
> - 多了一个 `serve_onnx.py`：页面、接口、返回结构与 `server.py` 完全一致，但编码器用
>   `model/onnx/encoder_int8_static.onnx`（29 MB，onnxruntime），**没有 torch 也能把页面跑起来**；
> - `model/onnx/encoder_int8_static.onnx` 已入库；`model/checkpoint_best.pkl`（342 MB）未入库，
>   需要原版 torch 推理时请从作者仓库 `maxxu05/pulseppg` 取该文件放到 `model/` 下；
> - 两种运行方式的读数有差（torch 版为准），见仓库根 `README.md` 的"系统演示"一节；
> - `data/raw/` 只保留了 `PPG-BP dataset.xlsx`（原始 1000 Hz txt 片段未入库，`process_ppgbp.py` 需要时需另行准备）。


## 论文在做什么

Pulse-PPG 是一个面向可穿戴设备的 PPG 基础模型。PPG 是用光测量皮下血容量变化得到的脉搏波。作者认为，只在干净的临床数据上训练，模型到了日常佩戴时容易失效，因为真实记录里有运动和光照干扰。

他们的做法是：先在一份大规模、未清洗的野外手表数据上做自监督学习，不使用心率或血压标签。学习分两步。先训练一个基序距离，用来判断两段波形在形态上是否接近。再用这个距离做相对对比学习，使生理上更接近的片段在向量空间里更靠近。训练好的网络不直接输出心率或血压，而是把任意长度的单通道脉搏压成一个 512 维向量。论文再用这个向量，在多个公开数据集上做线性探测，检验它是否带有心率、血压、压力、活动等信息。

本作业没有改这份预训练权重，也没有重做野外数据上的自监督训练。演示只使用已经发布的残差网络，并在 PPG-BP 的 512 维向量上拟合了三个岭回归模型。

## 环境与依赖

本机使用 Anaconda base，Python 3.13.9，解释器为 `D:\anaconda3\python.exe`。

```powershell
python -m pip install torch numpy pandas scipy scikit-learn joblib matplotlib tqdm fastapi uvicorn python-multipart
```

| 包 | 用途 |
|---|---|
| torch | 运行预训练残差网络 |
| numpy、pandas、scipy | 处理原始波形，并读写 csv |
| scikit-learn、joblib | 拟合和加载三个岭回归模型 |
| matplotlib、tqdm | 网络文件在导入时会用到 |
| fastapi、uvicorn、python-multipart | 本地网页和文件上传 |

程序里的路径都相对 `server.py` 所在目录，不写死盘符。整个文件夹换到别的位置后，在该目录执行 `python server.py` 即可。打包成 zip 发给其他同学时，对方安装上表中的包后也可以运行。有 NVIDIA 显卡会用 GPU，没有则用 CPU。不需要再下载数据集或预训练权重，这些已经在目录里。

## 打开网页

```powershell
python server.py
```

浏览器打开 http://127.0.0.1:8000 。点击「上传脉搏波」，选择一个 csv。

演示用的完整 10 秒波形在 `data/demo/`，例如 `demo_1.csv`。这是随机生成的、符合外部实验环境的不规则波形，没有单独的标注。`data/waveforms/` 里是 PPG-BP 处理后的原始切段，很多两端是补零。无论文件来自哪里，页面都只显示估计值。

文件须是一列数字，采样率 50 Hz，共 500 个点。可以把文件拖进波形区域，也可以点击按钮选择。第二次上传会替换当前波形和三个数字，上传内容不会写进项目目录。

上传之后的计算顺序：

1. 读入 500 个采样点。
2. 送入预训练的 1D ResNet（`model/checkpoint_best.pkl`）。
3. 得到一个 512 维向量。
4. 这个向量分别进入三个岭回归模型，输出心率（次/分钟）、收缩压（mmHg）和舒张压（mmHg）。

页面脚本是本地的 `web/vue.global.prod.js`，打开网页时不再从网上加载 Vue。

## 命令行预测

```powershell
python predict.py data/demo/demo_1.csv
```

输出 `hr`、`sysbp`、`diasbp`。计算顺序与网页相同。

重新拟合三个岭回归模型时执行 `python train_heads.py`。它只更新 `model/heads/` 里的模型，不更新 `checkpoint_best.pkl`。拟合使用训练集 369 条和验证集 123 条；测试集 123 条只用来计算误差。测试集上的平均绝对误差约为：心率 5.3 次/分钟，收缩压 15.2 mmHg，舒张压 9.5 mmHg。

## 数据集来历

演示里带标注的波形来自 PPG-BP（Liang 等，Scientific Data 2018）。这是桂林的一份指尖 PPG 数据，219 名受试者，每人 3 段约 2.1 秒的记录，采样率 1000 Hz。原始文件在 `data/raw/Data File/0_subject/`，例如 `10_1.txt`：一行、制表符分隔的采样值。收缩压、舒张压和心率在 `data/raw/Data File/PPG-BP dataset.xlsx`，按受试者编号对应。`process_ppgbp.py` 的 `read_segment` 读的就是这些 txt。

Pulse-PPG 的预训练数据不是这份 PPG-BP。预训练用的是作者自己的野外手表记录，权重随论文发布。PPG-BP 只用来拟合和检查三个岭回归模型。

每一段由 `process_ppgbp.py` 的 `process_segment` 处理，再由 `write_csv` 存成一列数字：

1. `read_segment`：`pandas.read_csv(..., sep="\t")` 读入这一列，用 `[:-1]` 去掉最后一个点。
2. `zscore`：减去均值再除以标准差。
3. `bandpass`：`scipy.signal.cheby2` 做 4 阶、0.5–12 Hz 的带通，`filtfilt` 滤波；接着用 50 毫秒滑动平均再滤一次。
4. `to_50hz`：`scipy.signal.resample_poly` 从 1000 Hz 降到 50 Hz，大约剩下 100 个点。
5. `pad_to_10s`：`numpy.pad` 左右补 0，凑成 500 个点。
6. `numpy.savetxt` 写成 csv，文件名如 `0002_1.csv`。

因此 `data/waveforms/` 里很多文件两端是直线。`data/demo/` 中是随机生成的、符合外部实验环境的不规则波形，用来演示整段都有波形时的上传效果。

按论文的受试者名单分成三份数组：训练 369 条、验证 123 条、测试 123 条。csv 全部放进 `data/waveforms/`，只是演示时好选文件，三份数组仍然分开保存。

## 网络分层

输入是形状为 `(1, 1, 500)` 的单通道波形。

1. 实例归一化，作用在这一条波形上。
2. 卷积，核宽 11，1 个通道变为 128 个通道，步长 1，接着批归一化和 ReLU。
3. 残差块 0–3，通道数保持 128。块 1 和块 3 的步长为 2，时间长度减半。
4. 残差块 4–7。块 4 把通道从 128 增到 256。块 5 和块 7 的步长为 2。
5. 残差块 8–11。块 8 把通道从 256 增到 512。块 9 和块 11 的步长为 2。
6. 沿时间取最大值，时间维消失，剩下 512 个数。

每个残差块里有两次卷积，并带有批归一化、ReLU 和一条把输入加回去的捷径。论文中的这个网络约有 2850 万个参数。`model/checkpoint_best.pkl` 是这些参数的预训练结果，演示时不再更新。

## 目录

```
data/raw/Data File/0_subject/   原始 txt，1000 Hz，供 process_ppgbp.py 读取
data/raw/Data File/PPG-BP dataset.xlsx   原始心率和血压表
data/demo/          演示用的 10 秒波形
data/waveforms/     615 个由 PPG-BP 处理得到的 csv
data/labels.csv     上述 csv 的心率、血压和 train/val/test 标记
data/train_*.npy    369 条，用于拟合岭回归模型
data/val_*.npy      123 条，与训练集一起拟合
data/test_*.npy     123 条，不参与拟合
model/checkpoint_best.pkl   预训练 1D ResNet 的权重
model/ResNet1D_Net.py       该残差网络的结构
model/heads/        hr.joblib、sysbp.joblib、diasbp.joblib
web/index.html      演示页面
web/vue.global.prod.js      页面使用的 Vue，本地文件
server.py           网页服务
predict.py          命令行预测
train_heads.py      拟合三个岭回归模型
process_ppgbp.py    把一段原始 txt 处理成 500 点波形
```
