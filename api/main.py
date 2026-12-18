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
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError

from api.llm import LLM_MODEL, ilandan_bilgi_cikar, tahmini_acikla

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
    version="0.2.0",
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


class IlanMetni(BaseModel):
    """Kullanıcının yapıştırdığı serbest ilan metni."""
    metin: str = Field(min_length=10, examples=[
        "Sahibinden 2017 Renault Clio 1.5 dCi Joy, dizel, manuel vites, "
        "140 bin km, beyaz. 2 parça boyalı, değişen yok."
    ])


ZORUNLU_ALANLAR = ["marka", "seri", "yil", "kilometre"]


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


def fiyat_tahmini(arac: AracBilgisi) -> dict:
    """Random Forest modeliyle fiyat tahmini ve aralığı hesaplar."""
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


@app.get("/")
def durum():
    """API'nin çalıştığını, kullanılan modelleri ve başarısını gösterir."""
    return {
        "durum": "calisiyor",
        "fiyat_modeli": metrikler["secilen_model"],
        "basari": metrikler["sonuclar"][metrikler["secilen_model"]],
        "llm_modeli": LLM_MODEL,
    }


@app.post("/tahmin")
def tahmin_et(arac: AracBilgisi):
    """Araç bilgilerinden tahmini piyasa değerini ve bir fiyat aralığı döndürür."""
    return fiyat_tahmini(arac)


@app.post("/ilan-oku")
def ilan_oku(ilan: IlanMetni):
    """Serbest ilan metnini LLM ile okur, araç bilgilerini çıkarır ve fiyat tahmini yapar."""
    try:
        bilgi = ilandan_bilgi_cikar(ilan.metin)
    except Exception as hata:
        raise HTTPException(status_code=503,
                            detail=f"LLM servisine ulaşılamadı. Ollama açık mı? ({hata})")

    bilgiler = bilgi.model_dump()
    eksik = [alan for alan in ZORUNLU_ALANLAR if bilgiler.get(alan) is None]
    if eksik:
        return {"bilgiler": bilgiler, "eksik_alanlar": eksik, "tahmin": None}

    try:
        arac = AracBilgisi(**bilgiler)
    except ValidationError as hata:
        return {"bilgiler": bilgiler, "eksik_alanlar": [], "tahmin": None,
                "hata": f"Bilgiler geçerli aralıkta değil: {hata.errors()[0]['msg']}"}

    return {"bilgiler": bilgiler, "eksik_alanlar": [], "tahmin": fiyat_tahmini(arac)}


@app.post("/aciklama")
def aciklama(arac: AracBilgisi):
    """Fiyat tahmini yapar ve LLM ile kullanıcıya sade bir açıklama yazar."""
    sonuc = fiyat_tahmini(arac)
    try:
        metin = tahmini_acikla(arac.model_dump(exclude_none=True), sonuc)
    except Exception as hata:
        raise HTTPException(status_code=503,
                            detail=f"LLM servisine ulaşılamadı. Ollama açık mı? ({hata})")
    return {**sonuc, "aciklama": metin}
