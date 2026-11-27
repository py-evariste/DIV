import numpy as np
from scipy.signal import butter, sosfiltfilt, detrend, iirnotch, filtfilt

# 滤波参数统一从 config.py 读取
import config


# ============================================================
# Vérification des données EEG / EEG 数据检查
# ============================================================

def check_eeg(eeg):
    """
    Vérifier le format et la validité des données EEG.
    检查 EEG 数据格式和有效性。

    Format attendu / 预期格式 :
        (canaux, échantillons)
        (通道数, 采样点数)

    Exemple / 示例 :
        (2, 500) -> O1, O2
    """

    eeg = np.asarray(eeg, dtype=np.float64)

    # Vérifier les dimensions
    # 检查数据维度
    if eeg.ndim != 2:
        raise ValueError(
            "EEG doit avoir la forme (canaux, échantillons) / "
            "EEG 必须是 (通道数, 采样点数)"
        )

    # Vérifier NaN et Inf
    # 检查 NaN 和无穷大
    if not np.isfinite(eeg).all():
        raise ValueError(
            "EEG contient NaN ou Inf / "
            "EEG 中存在 NaN 或 Inf"
        )

    return eeg


# ============================================================
# Filtre passe-bande / 带通滤波
# ============================================================

def bandpass_filter(
    eeg,
    fs,
    lowcut=config.LOWCUT,
    highcut=config.HIGHCUT,
    order=4
):
    """
    Appliquer un filtre passe-bande Butterworth.
    使用 Butterworth 带通滤波器。
    """

    # Vérifier que la fréquence haute est inférieure
    # à la fréquence de Nyquist.
    # 检查高截止频率是否低于奈奎斯特频率。
    if highcut >= fs / 2:
        raise ValueError(
            "highcut doit être inférieur à fs/2 / "
            "highcut 必须小于 fs/2"
        )

    # Création du filtre Butterworth en format SOS
    # 使用 SOS 形式创建 Butterworth 滤波器
    sos = butter(
        order,
        [lowcut, highcut],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    # Filtrage aller-retour pour éviter
    # le décalage de phase.
    # 双向滤波，减少相位偏移。
    filtered = sosfiltfilt(
        sos,
        eeg,
        axis=-1
    )

    return filtered


# ============================================================
# Suppression des artefacts / 伪迹处理
# ============================================================

def artifact_processing(eeg, fs):
    """
    Traitement des artefacts EEG.
    EEG 伪迹处理。

    IMPORTANT :
    Cette fonction est réservée pour les données EEG réelles.
    La méthode sera choisie après l'arrivée du matériel
    et l'observation des vrais signaux.

    重要：
    这个函数暂时给真实 EEG 的伪迹处理预留。
    等硬件到达并观察真实信号以后，
    再决定具体采用什么方法。
    """

    # TODO :
    # À définir après l'acquisition des vrais EEG.
    # 获取真实 EEG 后再确定。

    # Possibilités futures / 未来可能处理：
    #
    # - mouvements des yeux / 眼动
    # - clignements / 眨眼
    # - activité musculaire / 肌电
    # - mouvements de la tête / 头部运动
    # - mauvais contact des électrodes / 电极接触不良
    # - fenêtres anormales / 异常窗口

    return eeg


# ============================================================
# Filtre Notch / 陷波滤波
# ============================================================

def notch_processing(eeg, fs, freq=config.NOTCH_FREQ, quality=30):
    """
    Filtre Notch pour supprimer l'interférence du secteur.
    Notch 陷波滤波，去除工频干扰。

    50 Hz en France / 法国（和中国）工频为 50 Hz
    """

    # Vérifier que la fréquence est inférieure à Nyquist
    # 检查陷波频率低于奈奎斯特频率
    if freq >= fs / 2:
        return eeg

    b, a = iirnotch(freq, quality, fs=fs)

    # Filtrage aller-retour / 双向滤波，不产生相位偏移
    return filtfilt(b, a, eeg, axis=-1)


# ============================================================
# Pipeline principal / 主要预处理流程
# ============================================================

def preprocess_eeg(
    eeg,
    fs=config.FS,
    use_notch=True,
    use_artifact_processing=False
):
    """
    Pipeline principal de prétraitement EEG.
    EEG 主要预处理流程。

    Entrée / 输入 :
        eeg : (canaux, échantillons)
              (通道数, 采样点数)

        fs : fréquence d'échantillonnage
             采样率

    Sortie / 输出 :
        EEG prétraité
        预处理后的 EEG
    """

    # --------------------------------------------------------
    # Étape 1 : Vérification
    # 第一步：数据检查
    # --------------------------------------------------------

    eeg = check_eeg(eeg)


    # --------------------------------------------------------
    # Étape 2 : Detrend
    # 第二步：去趋势
    # --------------------------------------------------------

    eeg = detrend(
        eeg,
        axis=-1,
        type="linear"
    )


    # --------------------------------------------------------
    # Étape 3 : Filtre passe-bande
    # 第三步：带通滤波
    # --------------------------------------------------------

    eeg = bandpass_filter(
        eeg,
        fs=fs,
        lowcut=config.LOWCUT,
        highcut=config.HIGHCUT,
        order=4
    )


    # --------------------------------------------------------
    # Étape 4 : Filtre Notch 50 Hz
    # 第四步：Notch 50 Hz 陷波（默认开启）
    # --------------------------------------------------------

    if use_notch:
        eeg = notch_processing(
            eeg,
            fs,
            freq=config.NOTCH_FREQ
        )


    # --------------------------------------------------------
    # Étape 5 : Traitement des artefacts (optionnel)
    # 第五步：伪迹处理（暂时可选）
    # --------------------------------------------------------

    if use_artifact_processing:
        eeg = artifact_processing(
            eeg,
            fs
        )


    # --------------------------------------------------------
    # Sortie
    # 输出
    # --------------------------------------------------------

    return eeg


# ============================================================
# Traitement d'un dataset complet
# 整个数据集的批量预处理
# ============================================================

def preprocess_dataset(
    X,
    fs=config.FS,
    use_notch=True,
    use_artifact_processing=False
):
    """
    Prétraiter plusieurs fenêtres EEG.
    批量处理多个 EEG 窗口。

    Format attendu / 预期格式 :

        X.shape =
        (N, canaux, échantillons)

    Exemple / 示例 :

        (2000, 2, 500)
    """

    X = np.asarray(X)

    if X.ndim != 3:
        raise ValueError(
            "X doit avoir la forme (N, canaux, échantillons) / "
            "X 必须是 (N, 通道数, 采样点数)"
        )

    processed = []

    # Traiter chaque fenêtre EEG
    # 逐个处理 EEG 窗口
    for eeg in X:

        eeg_processed = preprocess_eeg(
            eeg,
            fs=fs,
            use_notch=use_notch,
            use_artifact_processing=use_artifact_processing
        )

        processed.append(eeg_processed)

    return np.stack(processed)