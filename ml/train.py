"""
Araç fiyat tahmin modellerini eğitir, karşılaştırır ve en iyisini kaydeder.
Çalıştırma (proje klasöründen):  python ml/train.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

KLASOR = Path(__file__).resolve().parent
VERI = KLASOR / "data" / "processed" / "arac_temiz.csv"
MODEL_KLASORU = KLASOR / "models"

# Modelin kullanacağı sütunlar
KATEGORIK = ["marka", "seri", "model", "vites_tipi", "yakit_tipi", "kasa_tipi", "renk", "kimden"]
SAYISAL = ["yas", "kilometre", "motor_hacmi", "motor_gucu",
           "degisen_sayisi", "boyali_sayisi", "hasar_bilgisi_var"]
HEDEF = "fiyat"

# Raporda geçen iki model + karşılaştırma için Random Forest
MODELLER = {
    "Coklu Dogrusal Regresyon": LinearRegression(),
    "Karar Agaci": DecisionTreeRegressor(max_depth=20, min_samples_leaf=5, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                           n_jobs=-1, random_state=42),
}


def on_isleyici():
    """Metin sütunlarını sayıya çevirir, boşlukları doldurur, sayıları ölçekler."""
    kategorik = Pipeline([
        ("doldur", SimpleImputer(strategy="constant", fill_value="Bilinmiyor")),
        # Az görülen (10'dan az) değerleri tek bir 'diğer' grubunda toplar,
        # eğitimde hiç görülmemiş bir değer gelirse hata vermez
        ("kodla", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)),
    ])
    sayisal = Pipeline([
        ("doldur", SimpleImputer(strategy="median")),
        ("olcekle", StandardScaler()),
    ])
    return ColumnTransformer([
        ("kategorik", kategorik, KATEGORIK),
        ("sayisal", sayisal, SAYISAL),
    ])


def model_kur(regresor):
    """Ön işleme + model. Fiyatın logaritması üzerinde eğitir:
    fiyatlar 100 bin ile 7 milyon arasında çok geniş dağıldığı için
    log dönüşümü modellerin daha dengeli öğrenmesini sağlar."""
    return Pipeline([
        ("on_isleme", on_isleyici()),
        ("regresor", TransformedTargetRegressor(
            regressor=regresor, func=np.log1p, inverse_func=np.expm1)),
    ])


def main():
    df = pd.read_csv(VERI, dtype={sutun: "object" for sutun in KATEGORIK})
    X = df[KATEGORIK + SAYISAL]
    y = df[HEDEF]

    # Verinin %80'iyle eğit, modelin hiç görmediği %20'siyle test et
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    print(f"Eğitim: {len(X_egitim)} ilan, Test: {len(X_test)} ilan\n")

    sonuclar = {}
    en_iyi_ad, en_iyi_model, en_iyi_mape = None, None, float("inf")

    for ad, regresor in MODELLER.items():
        print(f"{ad} eğitiliyor...")
        model = model_kur(regresor)
        model.fit(X_egitim, y_egitim)
        tahmin = model.predict(X_test)

        sonuc = {
            "R2": round(float(r2_score(y_test, tahmin)), 4),
            "MAE_TL": int(mean_absolute_error(y_test, tahmin)),
            "MAPE_yuzde": round(float(mean_absolute_percentage_error(y_test, tahmin)) * 100, 2),
        }
        sonuclar[ad] = sonuc
        print(f"  R2 = {sonuc['R2']:.3f} | Ortalama hata = {sonuc['MAE_TL']:,} TL "
              f"| Ortalama yüzde hata = %{sonuc['MAPE_yuzde']}\n")

        if sonuc["MAPE_yuzde"] < en_iyi_mape:
            en_iyi_ad, en_iyi_model, en_iyi_mape = ad, model, sonuc["MAPE_yuzde"]

    MODEL_KLASORU.mkdir(exist_ok=True)
    joblib.dump(en_iyi_model, MODEL_KLASORU / "fiyat_modeli.joblib")

    bilgi = {
        "secilen_model": en_iyi_ad,
        "sonuclar": sonuclar,
        "kategorik_sutunlar": KATEGORIK,
        "sayisal_sutunlar": SAYISAL,
        "veri": "arabam.com ilanları, Haziran 2025 (Kaggle)",
    }
    (MODEL_KLASORU / "metrikler.json").write_text(
        json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"En iyi model: {en_iyi_ad} -> ml/models/fiyat_modeli.joblib olarak kaydedildi")

    # Kaydedilen modelle örnek bir tahmin
    ornek = pd.DataFrame([{
        "marka": "Renault", "seri": "Clio", "model": "1.5 dCi Joy",
        "vites_tipi": "Düz", "yakit_tipi": "Dizel", "kasa_tipi": "Hatchback/5",
        "renk": "Beyaz", "kimden": "Sahibinden",
        "yas": 8, "kilometre": 140000, "motor_hacmi": 1461, "motor_gucu": 90,
        "degisen_sayisi": 0, "boyali_sayisi": 2, "hasar_bilgisi_var": 1,
    }])
    print(f"Örnek: 2017 Renault Clio, 140.000 km, 2 boyalı -> "
          f"{en_iyi_model.predict(ornek)[0]:,.0f} TL")


if __name__ == "__main__":
    main()