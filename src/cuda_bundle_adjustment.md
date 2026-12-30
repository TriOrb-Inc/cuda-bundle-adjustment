# cuda_bundle_adjustment.cpp

## 目的

`cuda_bundle_adjustment` は GPU 上の bundle adjustment 計算を提供する module です。同梱コードまたは参照実装の役割を、このリポジトリの文脈で素早く把握できるようにします。

## 対象範囲

- 対象 source: `slam-core/3rd/cuda-bundle-adjustment/src/cuda_bundle_adjustment.cpp`
- 判定条件: 915 行のため sidecar 文書を維持対象にする
- 主な定義: `CudaBlockSolver`、`ProfileItem`、`PLIndex`、`CudaBundleAdjustmentImpl`、`get_time_point`、`get_duration`、`ScalarCast`、`IntCast`
- 主な依存: `cuda_bundle_adjustment.h`、`algorithm`、`unordered_map`、`unordered_set`、`chrono`、`constants.h`

## 現状

`ExtrinsicsVertex::intrinsicDofs` を 2、3、4、8 のいずれかに指定すると、カメラごとに全観測で共有する内部パラメータを機体姿勢・ランドマークとともに最適化する。指定したカメラでは頂点の `intrinsics` を初期値に使う。カメラの取付姿勢はすべて固定し、推定するカメラ間では自由度をそろえる。既定の 0 は従来どおり観測または姿勢頂点で指定した値を使う。

主点のみの2変数に、焦点距離の共通補正を加えると3変数、縦横独立の補正を加えると4変数となる。8変数ではさらに魚眼レンズの歪み係数を推定する。3変数の補正では `fx - fy` を保つ。`optimize()` の終了時に初期値と累積補正量から出力を組み直すため、連続して呼び出しても前回までの補正が二重に加算されない。`tests/test_shared_intrinsics.cpp` では通常の加算と固定小数点加算の両方で、補正量の復元と再実行を検査する。

`initialStatistics()` は最初の正規方程式を作る前に評価した総χ²、視覚項、相対姿勢項を返す。
反復番号は -1。初期値を求めるためのGPU計算は追加しない。
`batchStatistics()` は従来どおり反復終了時の値だけを保持する。初期値を含めて反復数を数えない。
`TRIORB_CUDA_BA_TRACE=1` では、更新前と各試行の誤差の内訳も記録する。

姿勢頂点ごとに `fixedDofMask` を読み、1つでも成分固定があるときだけ `PoseConstraints` を使う。固定頂点とセンサー外部姿勢のスロットは対象外。姿勢のみの場合は対角ブロックの複製を使い、ランドマークも解く場合はSchur補行列に制約を適用する。再試行時には復元した姿勢から基底を計算し直す。

### 主な構成
- `CudaBlockSolver` がこの module の主要な構成要素になっている
- `ProfileItem` がこの module の主要な構成要素になっている
- `PLIndex` がこの module の主要な構成要素になっている
- `CudaBundleAdjustmentImpl` がこの module の主要な構成要素になっている
- `get_time_point` がこの module の主要な構成要素になっている
- `get_duration` がこの module の主要な構成要素になっている

### 連携境界
- `cuda_bundle_adjustment.h` と連携しながら責務を完結させる
- `algorithm` と連携しながら責務を完結させる
- `unordered_map` と連携しながら責務を完結させる
- `unordered_set` と連携しながら責務を完結させる
- `chrono` と連携しながら責務を完結させる
- `constants.h` と連携しながら責務を完結させる

## 実装上の判断

- `setMaxMeanPoseDisplacement()` は各 `optimize()` 開始時の機体中心を基準に、世界座標系での平均移動距離を制限する。初回の更新候補が上限を超えた場合は、同じグラフで LM 法の減衰を強めて再試行する。更新を一度でも採用した後は、誤差が減っても上限を超えた時点で姿勢とランドマークを直前の解に戻して反復を終了する。固定姿勢と外部パラメータは集計しない。移動距離が 1e-9 m 以下かつ回転量が 1e-9 度以下の姿勢を除き、その場で回転した姿勢も平均に含める。既定値の 0 では反復中の姿勢の転送は発生しない。

- `setMinimumMonocularDepth()` は座標と同じ単位で単眼観測の光軸深度を指定する。既定値の0では追加のメモリ確保もカーネル起動もしない。姿勢と点を同時に解く場合に限り、試行姿勢と取付け姿勢を反映してから点を補正し、実際の残差で試行を判定する。LM法の予測改善量には姿勢の成分固定と同様に補正前の解を使う。

- 固定小数点で集計するときは、LM法で採用した試行の残差、投影点、視覚・相対姿勢の誤差を次の反復で使う。棄却時は姿勢と点だけが復元されるため、その試行の残差を再利用しない。浮動小数点で加算順によって結果が変わる経路では各反復で再計算する。
- 姿勢とランドマークの正規方程式は、実際に加算するバッファだけをゼロで初期化する。固定小数点から変換する際は外部パラメータを含む全要素を上書きする。

- 線形解法が失敗した LM 試行では、解法器が増分 buffer を更新していないため、姿勢・ランドマークの `update` と候補誤差評価を行わない。対角成分と solution snapshot を復元して lambda を増やし、次の試行へ進む。これにより未初期化値または前回の増分を一時適用せず、既存の retry 回数と lambda 系列を維持する。

- 同梱コードは upstream や参照実装としての責務を尊重し、この文書ではこのリポジトリから見た役割に絞って説明する。
- project 固有の判断は wrapper や利用側へ寄せ、この file 自体の変更理由を追いやすくする。
- 長大 file でも source 本体は read-only 前提で扱い、補足説明は sidecar 文書へ追加する。
- `TRIORB_CUDA_BA_TRACE=1` を付けると、Schur complement、CSR 変換、線形 solver 呼び出し、LM iteration の前後を `stderr` へ出して、Jetson 上の hang 箇所を段階別に追える。
- joint extrinsics solve (`TRIORB_OPTIMIZE_EXTRINSICS_JOINT=1`) では、`CudaBlockSolver` が host 側で edge ごとの direct `Hsc(body, ext)` slot (`edge2HscPE_`) を解決し、GPU 側の `HscDirect` へ `Jp^TΩJe` を積ませる。`Hpl` / `Hschur` だけでは direct pose-ext coupling を表現できず `factorize failed` に落ちるため、host/device 両方でこの追加配線を持つ。
- Schur multiply index 用の `d_HscMulBlockIds_` は、`Hsc_.nmulBlocks()` ではなく `HplBlockPos_` の landmark column ごとの row-slot pair 数 `sum(n * (n + 1) / 2)` から確保する。`Hsc_.nmulBlocks()` は unique Schur row pair 数であり、multi-camera / joint-ext edge で `Hpl` 側に duplicate slot が残る problem では kernel の実書き込み数より小さくなる。
- `TRIORB_CUDA_BA_TRACE=1` では `Hschur multiply slots: hsc_unique_pairs=..., hpl_pair_capacity=..., hpl_blocks=...` を出し、`Hsc` dedup 数と実際の `Hpl` pair 列挙上限を比較できるようにしている。
- `TRIORB_CUDA_BA_DETERMINISTIC_ACCUM=1` では、通常の body-only Local BA でも pose block `Hpp` / `bp` を fixed-point int64 mirror 経由で積算する。joint extrinsics 用に導入された `d_Hpp_int_ext_` / `d_bp_int_ext_` は名前を維持しているが、現在は全 pose slot を覆う full-size mirror として扱う。これにより body-only Local BA が `atomicAdd(double*)` に戻る経路を避ける。
- `CudaBundleAdjustmentImpl` の top-level 2D / 3D edge container は `std::vector` とし、wrapper が受け取った FFI edge 配列の追加順を保つ。以前の `std::unordered_set<Edge*>` は pointer hash の iteration order に依存し、同一 `VisualBaProblem` でも `computeErrors()` の edge reduction order と `initial_chi2` が run 間で変わる原因になっていた。重複挿入は別の `std::unordered_set` で O(1) に保ち、既存の connected-edge set は vertex 側の `unordered_set` に残す。
- LM iterationの目的関数はcombinedに加え、Visual側の既存Huber適用値とrelative pose側を別集計する。accepted stateと対応する両値をwrapperへ返し、外側のVisual品質gateへrelative costを混ぜない。

## 目標

- upstream 更新や参照比較時に、この file を導入している理由と利用位置を短時間で確認できる状態を保つ。
- project 側の差分が必要になった場合でも、変更理由を wrapper 側文書と合わせて追えるようにする。
- Schur complement 構造の host-side dedup と GPU-side pair enumeration の差を明示し、bad input があっても CUDA illegal address ではなく診断可能な失敗へ閉じる。

## 関連

- `slam-core/3rd/cuda-bundle-adjustment/src/cuda_bundle_adjustment.cpp`
- `slam-core/3rd/cuda-bundle-adjustment/src/cuda_bundle_adjustment.md`
- `slam-core/3rd/cuda-bundle-adjustment/src/cuda_linear_solver.md`
- `slam-core/3rd/cuda-bundle-adjustment/src/sparse_block_matrix.md`
