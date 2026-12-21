# 徐爽给护肤品公司做了什么？

[看面部护肤油的一条视频怎么准备](https://joyce9896.github.io/frontier-ai-courses/FDE-Field-Guide/skincare/lab/) · [上篇项目全流程](../guide.html)

先读 index.html，了解徐爽交付的软件怎么帮编导和摄影师准备同一条小红书视频。

[附录研究页](https://joyce9896.github.io/frontier-ai-courses/FDE-Field-Guide/skincare/lab/research.html)用另一家品牌的棉片举例，演示换个问题后要不要换镜头。下方数据与程序属于这个附录。

## 三组独立证据

- [Datawhale《FDE100 案例集·浙江篇》图 2、图 3](https://datawhale.oss-cn-hangzhou.aliyuncs.com/SEO/Datawhale%20FDE100%E6%A1%88%E4%BE%8B%E9%9B%86%E6%B5%99%E6%B1%9F%E7%AF%87.pdf#page=120)显示账号可见目录与分析样本的 ID 交集为 83。九类计数在 [xu.csv](xu.csv)。未查到原始选样算法或 83 条私有明细。
- [薇诺娜小红书](https://www.xiaohongshu.com/user/profile/5a9cfa724eacab219e9645da)的 10 张公开卡片只用来演示筛选。可见心形计数、播放标志和配对理由见 [winona.csv](winona.csv)。公开页未提供可核实的单条详情。
- [Glow Recipe Shorts](https://www.youtube.com/@GlowRecipe/shorts) 2026 年 12 月 20 日快照。目录只取前 332 个不同 ID，没有按互动选。83 条来自此快照，和原案样本等量，**没有混合两个账号的数据**。本研究无品牌委托或内部审批。

## 核验与复用

1. 用浏览器打开 research.html，离线也能筛选和练习。素材仅作观察，未附视频、音轨或第三方图像。
2. 打开 [catalog.csv](catalog.csv) 检查每组四条的去留。[sample.csv](sample.csv) 包含 249 条预览观察、主标签、疑点、复拍建议和模型对照。选题来自标题和画面，初标按画面判断。三张预览无精确时码。[audit.csv](audit.csv) 另外记录 12、14、20 号在官方播放器的时间点，未逐帧看完全部作品。
3. [methods.csv](methods.csv) 给出七类与一项暂缓、归纳和留出数。初标由本次研究的视觉模型完成。两次分类模型只读文字，样本含义与人工审核的真值有别。第二轮看过首轮结果，用同一批复测。
4. 将老板退稿记进 [review.csv](review.csv)，产品和笔记导出字段见 [intake.csv](intake.csv)。正式部署时分开存放内容、按日期采集的表现和审批状态。不要在公开仓库保存客户材料。
5. [knowledge.json](knowledge.json) 中 F1 是公开访谈，F2 是品牌文本，P1 是官网说明，U1 是其中一名顾客的经历。V 是镜头，R 是顾问提出的试拍规则。X1 测试跨产品拦截。顾问拟定的做法有待现场验证。两轮写作的原始记录是 brief.txt、out.json、brief2.txt、out2.json。分类记录在 prompt.txt、pred.json、prompts2.json、second.json 中。

## 复算

在本目录运行以下命令即可离线核对抽样、标签一致数和两次入选的知识卡。只用 Python 3 标准库。

```sh
python3 replay.py
```

可选本地模型复测。需自行已有 Ollama 服务及 qwen3:8b。以下调用只向本机模型发送研究包内的文字，打印结果，不会改写原记录。不同模型版本或运行环境可能得出不同结果。

```sh
python3 replay.py --local scripts
python3 replay.py --local labels
```

本次公开目录由以下命令列出，原始顺序可能随频道更新。复算以随附目录为准。

```sh
yt-dlp --ignore-config --flat-playlist --skip-download --playlist-end 332 -J --no-warnings 'https://www.youtube.com/@GlowRecipe/shorts'
```

影像观察以公开预览 hq1、hq2、hq3 和指定样本的官方播放器为依据。互动效果、用户占比、成交、是否投放及各拍法的优劣均未验证。
