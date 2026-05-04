# A7 Self-Supervised Image Lab

这是一个用于“模式识别与图像处理 A7 - Vibe Coding”作业的 Streamlit Web 应用示例。项目实现了一个简化版 MAE（Masked Autoencoder）思想：对图像进行 patch 遮挡，用轻量重建方法补全缺失区域，并可视化输入图、遮挡图、重建图、误差图和不同设置下的损失变化。

## 功能

- 上传图片或使用内置示例图片
- 选择遮挡比例、patch 大小、随机种子和重建方法
- 展示原图、遮挡后图像、模型/算法输出图、误差热力图
- 计算 MAE、MSE、PSNR 等重建指标
- 对比不同遮挡比例下的效果变化
- 提供简化的数据增强相似度演示

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 上传到 Streamlit Community Cloud

1. 新建 GitHub 仓库。
2. 上传以下内容：`app.py`、`requirements.txt`、`README.md`、`sample_images/` 文件夹。
3. 登录 Streamlit Community Cloud，选择该仓库，将主文件设置为 `app.py`，点击 Deploy。
4. 部署完成后，把生成的公开 URL 填入实验报告即可。

## 文件说明

- `app.py`：核心 Streamlit 应用源码。
- `requirements.txt`：依赖包列表。
- `sample_images/sample_landscape.png`：内置示例图片，可在没有上传图片时直接演示。
- `report/`：实验报告 Word 与 PDF。
- `assets/`：报告中使用的运行结果图。

## 使用的 Agent / LLM

- GPT-5.5 Thinking：用于需求拆解、Prompt 设计、代码生成、报告撰写与打包。
