# SigLIP 语义向量

`semantics::encode_image` 通过 `InferenceSession` 接收原始 BGR、BGRA 或灰度图。
预处理按模型声明的尺寸执行 RGB 转换、双三次插值、NCHW 排列及 `(pixel / 255 - 0.5) / 0.5`。
返回的 float32 向量已完成 L2 归一化，可直接写入关键帧的 `semantic_embedding`。
建图调用端负责判断当前是否提供可用图像引擎。

`semantics::load` 按指定关键帧的顺序从地图 SQLite 读取向量。
`semantics::rank` 对归一化后的查询向量和索引向量计算内积，返回相似度最高的时间戳与分数。
查询时，索引中每个关键帧都需要有效的语义向量。缺失、维度不一致、非有限数或零范数会报错。

## 独立验证

```sh
cmake -S semantics -B build/semantics -DCMAKE_BUILD_TYPE=Release
cmake --build build/semantics
ctest --test-dir build/semantics --output-on-failure
```

独立构建使用测试推理会话，不依赖 GPU。测试覆盖图像预处理、文本补齐和截断、注意力掩码、存储读取和排序。
已有文本查询向量时可从标准输入传入空格分隔的数值。每行输出时间戳和得分，以制表符分隔。

```sh
build/semantics/tinynav_semantic_query "$MAP_DIR" 5 < query-vector.txt
```

## 离线文本查询

在工程根目录启用 `TINYNAV_ENABLE_TENSORRT` 并构建 `tinynav_semantic_query`。
需要与图像编码器配对的 SigLIP 文本引擎和分词器文件。原版离线分词依赖 Python 的 `tokenizers` 包。
分词器输出补齐 id 及包含特殊标记的 token 列表。后续截断、补齐、掩码、推理和排序均在 C++ 执行。

```sh
python3 semantics/query_tokens.py "$MODELS/siglip_vit_b_16_webli_tokenizer.json" "a staircase" |
  build/semantics/tinynav_semantic_query "$MAP_DIR" 5 \
    "$MODELS/siglip_vit_b_16_webli_text_fp16_$(uname -m).plan"
```

文本查询只读取地图，不修改导航目标。
