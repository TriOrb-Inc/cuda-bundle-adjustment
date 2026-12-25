# cuda_linear_solver.cpp / cuda_linear_solver.h

## 目的

`cuda_linear_solver` は GPU 線形 solver の土台を提供する module です。同梱コードまたは参照実装の役割を、このリポジトリの文脈で素早く把握できるようにします。

## 対象範囲

- 対象 source: `slam-core/3rd/cuda-bundle-adjustment/src/cuda_linear_solver.cpp`、`slam-core/3rd/cuda-bundle-adjustment/src/cuda_linear_solver.h`
- 判定条件: 477 行のため sidecar 文書を維持対象にする
- 主な定義: `CusparseHandle`、`CusolverHandle`、`CusparseMatDescriptor`、`SparseSquareMatrixCSR`、`SparseCholesky`、`CuSparseCholeskySolver`、`SparseLinearSolverImpl`、`SparseLinearSolver`
- 主な依存: `Eigen/Core`、`Eigen/Sparse`、`cuda_linear_solver.h`、`iostream`、`vector`、`cuda_runtime.h`

## 現状

### 主な構成
- `CusparseHandle` がこの module の主要な構成要素になっている
- `CusolverHandle` がこの module の主要な構成要素になっている
- `CusparseMatDescriptor` がこの module の主要な構成要素になっている
- `SparseSquareMatrixCSR` がこの module の主要な構成要素になっている
- `SparseCholesky` がこの module の主要な構成要素になっている
- `CuSparseCholeskySolver` がこの module の主要な構成要素になっている

### 連携境界
- `Eigen/Core` と連携しながら責務を完結させる
- `Eigen/Sparse` と連携しながら責務を完結させる
- `cuda_linear_solver.h` と連携しながら責務を完結させる
- `iostream` と連携しながら責務を完結させる
- `vector` と連携しながら責務を完結させる
- `cuda_runtime.h` と連携しながら責務を完結させる

## 実装上の判断

- 疎行列の並べ替えが不要な場合、数値分解には呼び出し元のCSR値配列をそのまま渡す。並べ替える場合だけ作業用の配列に出力する。

- 同梱コードは upstream や参照実装としての責務を尊重し、この文書ではこのリポジトリから見た役割に絞って説明する。
- project 固有の判断は wrapper や利用側へ寄せ、この file 自体の変更理由を追いやすくする。
- 長大 file でも source 本体は read-only 前提で扱い、補足説明は sidecar 文書へ追加する。
- `TRIORB_CUDA_BA_ORDERING` で `metis` / `symrcm` / `symamd` / `symmdq` / `none` を切り替えられる。
- Jetson では `cusolverSpXcsrmetisndHost` が固まる run を避けるため、既定を `none` にして unordered factorization を優先する。
- `TRIORB_CUDA_BA_TRACE=1` を付けると、ordering 選択、symbolic analyze、factorize、solve の前後を `stderr` へ出して、CUDA solver の停止位置を切り分けられる。
- sparse Cholesky の `information` はfactorization試行ごとに更新する。LMはzero-pivot後に
  dampingを増やして同じsymbolic patternを再試行するため、前回の
  `NUMERICAL_ISSUE`を保持すると、正定値化した後続行列まで失敗扱いになりchi2不変で終了する。
- `TRIORB_CUDA_BA_LINEAR_SOLVER=auto|sparse|dense` で CUDA 線形 solver backend を切り替えられる。`auto` では既定で sparse Cholesky を使い、Jetson Orin なのに `BOARD=t186ref` を返す host のように `cusparseCreate()` が固まる環境だけ dense Cholesky へ自動退避する。
- dense backend は `Hschur` の CSR 値を host で dense 対称行列へ展開し、`cusolverDn{S,D}potrf/potrs` で GPU solve を続行する。`.79` のように `cusparse` だけ壊れて `cusolverDn` は使える host で full BA を止めないための退避経路である。

## 目標

- upstream 更新や参照比較時に、この file を導入している理由と利用位置を短時間で確認できる状態を保つ。
- project 側の差分が必要になった場合でも、変更理由を wrapper 側文書と合わせて追えるようにする。

## 関連

- `slam-core/3rd/cuda-bundle-adjustment/src/cuda_linear_solver.cpp`
- `slam-core/3rd/cuda-bundle-adjustment/src/cuda_linear_solver.h`
- `slam-core/3rd/cuda-bundle-adjustment/src/cuda_linear_solver.md`
- `slam-core/3rd/cuda-bundle-adjustment/src/cuda_bundle_adjustment.md`
- `slam-core/3rd/cuda-bundle-adjustment/src/sparse_block_matrix.md`
