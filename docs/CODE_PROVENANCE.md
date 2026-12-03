# Code provenance

Every script in this repository is the code that produced the results in the paper.
The only edits are path/configuration lines (marked `# [repo]`). The complete diff of
each file against its original source is listed below; files with an empty diff are
byte-for-byte identical in content to the original.

## `pipeline/01a_sample_lower_bands_run1.py`
Original: `New-Chess-Idea/Dataset-Download.ipynb, code cell 4`

```diff
@@ -33 +33 @@
-OUTPUT_DIR = "/content/drive/MyDrive/DBWS-Journal/raw_games"
+OUTPUT_DIR = os.environ.get("CCE_RAW_DIR", "data/raw_games")  # [repo] was Colab Drive path
```

## `pipeline/01b_sample_lower_bands_run2.py`
Original: `New-Chess-Idea/Dataset-Download.ipynb, code cell 8`

```diff
@@ -33 +33 @@
-OUTPUT_DIR = "/content/drive/MyDrive/DBWS-Journal/raw_games"
+OUTPUT_DIR = os.environ.get("CCE_RAW_DIR", "data/raw_games")  # [repo] was Colab Drive path
```

## `pipeline/01c_sample_2700plus_dumpscan.py`
Original: `New-Chess-Idea/Dataset-Download.ipynb, code cell 11`

```diff
@@ -49 +49 @@
-OUTPUT_DIR = "/content/drive/MyDrive/DBWS-Journal/raw_games"
+OUTPUT_DIR = os.environ.get("CCE_RAW_DIR", "data/raw_games")  # [repo] was Colab Drive path
```

## `pipeline/02_engine_features.py`
Original: `New-Chess-Idea/Codes- New Chess Idea.ipynb, code cell 15 (Stage 3)`

```diff
@@ -30,2 +30,2 @@
-DATA_DIR = "/content/drive/MyDrive/DBWS-Journal/raw_games"
-OUTPUT_DIR = "/content/drive/MyDrive/DBWS-Journal/features"
+DATA_DIR = os.environ.get("CCE_RAW_DIR", "data/raw_games")  # [repo] was Colab Drive path
+OUTPUT_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
@@ -39 +39 @@
-STOCKFISH_PATH = "/usr/games/stockfish"  # verify with `which stockfish`
+STOCKFISH_PATH = os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")  # [repo] configurable  # verify with `which stockfish`
```

## `pipeline/03_merge_bands.py`
Original: `New-Chess-Idea/Codes- New Chess Idea.ipynb, code cell 17`

```diff
@@ -6,0 +7,2 @@
+import os  # [repo] added for path configuration
+
@@ -9 +11 @@
-FEATURES_DIR = "/content/drive/MyDrive/DBWS-Journal/features"
+FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
```

## `pipeline/04_time_features.py`
Original: `New-Chess-Idea/Codes- New Chess Idea.ipynb, code cell 18`

```diff
@@ -19,0 +20,2 @@
+import os  # [repo] added for path configuration
+
@@ -22 +24 @@
-FEATURES_DIR = "/content/drive/MyDrive/DBWS-Journal/features"
+FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
```

## `pipeline/05_multipv_gap.py`
Original: `New-Chess-Idea/Codes- New Chess Idea.ipynb, code cell 34 (Stage 4)`

```diff
@@ -35,2 +35,2 @@
-DATA_DIR = "/content/drive/MyDrive/DBWS-Journal/raw_games"
-OUTPUT_DIR = "/content/drive/MyDrive/DBWS-Journal/features"
+DATA_DIR = os.environ.get("CCE_RAW_DIR", "data/raw_games")  # [repo] was Colab Drive path
+OUTPUT_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
@@ -44 +44 @@
-STOCKFISH_PATH = "/usr/games/stockfish"
+STOCKFISH_PATH = os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")  # [repo] configurable
```

## `pipeline/06_merge_gap.py`
Original: `New-Chess-Idea/Codes- New Chess Idea.ipynb, code cell 36`

```diff
@@ -11,0 +12,2 @@
+import os  # [repo] added for path configuration
+
@@ -15 +17 @@
-FEATURES_DIR = "/content/drive/MyDrive/DBWS-Journal/features"
+FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
```

## `pipeline/07_board_features.py`
Original: `New-Chess-Idea/Codes- New Chess Idea.ipynb, code cell 38 (Stage 5)`

```diff
@@ -31,2 +31,2 @@
-DATA_DIR = "/content/drive/MyDrive/DBWS-Journal/raw_games"
-OUTPUT_DIR = "/content/drive/MyDrive/DBWS-Journal/features"
+DATA_DIR = os.environ.get("CCE_RAW_DIR", "data/raw_games")  # [repo] was Colab Drive path
+OUTPUT_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
```

## `pipeline/08_merge_board_features.py`
Original: `New-Chess-Idea/Codes- New Chess Idea.ipynb, code cell 40`

```diff
@@ -8,0 +9,2 @@
+import os  # [repo] added for path configuration
+
@@ -11 +13 @@
-FEATURES_DIR = "/content/drive/MyDrive/DBWS-Journal/features"
+FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
```

## `pipeline/09_player_folds.py`
Original: `New-Chess-Idea/Codes- New Chess Idea.ipynb, code cell 41`

```diff
@@ -21,0 +22,2 @@
+import os  # [repo] added for path configuration
+
@@ -26 +28 @@
-FEATURES_DIR = "/content/drive/MyDrive/DBWS-Journal/features"
+FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
```

## `appendix_a/a1_a2_preliminary.py`
Original: `New-Chess-Idea/Scaler fix.ipynb, code cell 3`

```diff
@@ -33 +33 @@
-FEATURES_DIR = "/content/drive/MyDrive/DBWS-Journal/features"
+FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
```

## `src/dbws_common.py`
Original: `dbws_v2/dbws_common.py`

```diff
@@ -28,2 +28,3 @@
-PROJECT = os.path.dirname(HERE)
-FEATURES_DIR = os.path.join(PROJECT, "DBWS-Journal", "features")
+REPO = os.path.dirname(HERE)  # [repo] repository root
+# [repo] paths are configurable via environment variables (defaults: inside the repository)
+FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", os.path.join(REPO, "data", "features"))
@@ -31 +32,3 @@
-CACHE_DIR = os.path.join(HERE, "cache")
+CACHE_DIR = os.environ.get("CCE_CACHE_DIR", os.path.join(REPO, "data", "cache"))
+RESULTS_DIR = os.environ.get("CCE_RESULTS_DIR", os.path.join(REPO, "results", "runs"))
+ANALYSIS_DIR = os.environ.get("CCE_ANALYSIS_DIR", os.path.join(REPO, "results", "analysis"))
```

## `src/dbws_cv.py`
Original: `dbws_v2/dbws_cv.py`

```diff
@@ -49 +49 @@
-from dbws_common import FEATURE_SETS, HERE, load_band
+from dbws_common import FEATURE_SETS, HERE, RESULTS_DIR, load_band  # [repo] RESULTS_DIR from config
@@ -53 +52,0 @@
-RESULTS_DIR = os.path.join(HERE, "results")
```

## `src/run_all.py`
Original: `dbws_v2/run_all.py`

_No changes._

## `src/dbws_analyze.py`
Original: `dbws_v2/dbws_analyze.py`

```diff
@@ -30 +30 @@
-from dbws_common import HERE  # noqa: E402
+from dbws_common import HERE, RESULTS_DIR, ANALYSIS_DIR  # noqa: E402  [repo]
@@ -33,2 +33,2 @@
-RES = os.path.join(HERE, "results")
-OUT = os.path.join(HERE, "analysis")
+RES = RESULTS_DIR  # [repo]
+OUT = ANALYSIS_DIR  # [repo]
```

## `src/criticality_check.py`
Original: `dbws_v2/criticality_check.py`

```diff
@@ -22,3 +22 @@
-HERE = os.path.dirname(os.path.abspath(__file__))
-RES = os.path.join(HERE, "results")
-OUT = os.path.join(HERE, "analysis")
+from dbws_common import RESULTS_DIR as RES, ANALYSIS_DIR as OUT  # [repo] paths from config
```

## `src/robust_bootstrap.py`
Original: `dbws_v2/robust_bootstrap.py`

```diff
@@ -24 +24 @@
-from dbws_common import CACHE_DIR
+from dbws_common import CACHE_DIR, RESULTS_DIR, ANALYSIS_DIR  # [repo]
@@ -26,3 +26,2 @@
-HERE = os.path.dirname(os.path.abspath(__file__))
-RES = os.path.join(HERE, "results")
-OUT = os.path.join(HERE, "analysis")
+RES = RESULTS_DIR  # [repo]
+OUT = ANALYSIS_DIR  # [repo]
```
