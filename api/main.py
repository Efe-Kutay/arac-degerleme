"""
Araç değerleme API'si.
Çalıştırma (proje klasöründen):  uvicorn api.main:app --reload
Dokümantasyon ve test ekranı:    http://127.0.0.1:8000/docs
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

PROJE = Path(__file__).resolve().parent.parent
MODEL_YOLU = PROJE / "ml" / "models" / "fiyat_modeli.joblib"
METRIK_YOLU = PROJE / "ml" / "models" / "metrikler.json"
VERI_YILI = 2025  # Eğitim verisi Haziran 2025 ilanlarından

# Model, API açılırken bir kere yüklenir
model = joblib.load(MODEL_YOLU)
metrikler = json.loads(METRIK_YOLU.read_text(encoding="utf-8"))

app = FastAPI(
    title="Araç Değerleme API",
    description="Yapay Zeka Destekli Araç Değerleme ve Bakım Takip Platformu",
    version="0.1.0",
)


class AracBilgisi(BaseModel):
    """Kullanıcıdan gelen araç bilgileri. Zorunlu olmayanlar boş bırakılabilir."""
    marka: str = Field(examples=["Renault"])
    seri: str = Field(examples=["Clio"])
    model: str | None = Field(default=None, examples=["1.5 dCi Joy"])
    yil: int = Field(ge=1950, le=VERI_YILI, examples=[2017])
    kilometre: int = Field(ge=0, le=1_000_000, examples=[140000])
    vites_tipi: str | None = Field(default=None, examples=["Düz"])
    yakit_tipi: str | None = Field(default=None, examples=["Dizel"])
    kasa_tipi: str | None = Field(default=None, examples=["Hatchback/5"])
    renk: str | None = Field(default=None, examples=["Beyaz"])
    kimden: str | None = Field(default=None, examples=["Sahibinden"])
    motor_hacmi: float | None = Field(default=None, examples=[1461])
    motor_gucu: float | None = Field(default=None, examples=[90])
    degisen_sayisi: int | None = Field(default=None, ge=0, le=13, examples=[0])
    boyali_sayisi: int | None = Field(default=None, ge=0, le=13, examples=[2])


def bos_ise_nan(deger):
    """Boş gelen değeri modelin anladığı 'eksik' değere (NaN) çevirir."""
    return np.nan if deger is None else deger


def tabloya_cevir(arac: AracBilgisi) -> pd.DataFrame:
    """API'ye gelen bilgiyi, modelin eğitimde gördüğü sütun yapısına çevirir."""
    hasar_bilgisi_var = int(arac.degisen_sayisi is not None or arac.boyali_sayisi is not None)
    return pd.DataFrame([{
        "marka": arac.marka,
        "seri": arac.seri,
        "model": bos_ise_nan(arac.model),
        "vites_tipi": bos_ise_nan(arac.vites_tipi),
        "yakit_tipi": bos_ise_nan(arac.yakit_tipi),
        "kasa_tipi": bos_ise_nan(arac.kasa_tipi),
        "renk": bos_ise_nan(arac.renk),
        "kimden": bos_ise_nan(arac.kimden),
        "yas": VERI_YILI - arac.yil,
        "kilometre": arac.kilometre,
        "motor_hacmi": bos_ise_nan(arac.motor_hacmi),
        "motor_gucu": bos_ise_nan(arac.motor_gucu),
        "degisen_sayisi": arac.degisen_sayisi or 0,
        "boyali_sayisi": arac.boyali_sayisi or 0,
        "hasar_bilgisi_var": hasar_bilgisi_var,
    }])


@app.get("/")
def durum():
    """API'nin çalıştığını ve hangi modelin kullanıldığını gösterir."""
    return {
        "durum": "calisiyor",
        "model": metrikler["secilen_model"],
        "basari": metrikler["sonuclar"][metrikler["secilen_model"]],
    }


@app.post("/tahmin")
def tahmin_et(arac: AracBilgisi):
    """Araç bilgilerinden tahmini piyasa değerini ve bir fiyat aralığı döndürür."""
    fiyat = float(model.predict(tabloya_cevir(arac))[0])
    # Aralık için modelin test setindeki ortalama yüzde hatasını kullanıyoruz
    hata = metrikler["sonuclar"][metrikler["secilen_model"]]["MAPE_yuzde"] / 100
    return {
        "tahmini_fiyat": round(fiyat, -3),
        "alt_sinir": round(fiyat * (1 - hata), -3),
        "ust_sinir": round(fiyat * (1 + hata), -3),
        "para_birimi": "TRY",
        "not": "Haziran 2025 ilan fiyatlarına göre tahmindir.",
    }