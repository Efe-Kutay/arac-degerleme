"""
LLM yardımcıları: bilgisayarda çalışan Ollama üzerinden yerel bir dil modeli kullanır.
Modeli değiştirmek için sadece LLM_MODEL değerini değiştirmek yeterlidir.
"""
import json
import os
import re

import ollama
from pydantic import BaseModel

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")


class IlandanBilgi(BaseModel):
    """LLM'in ilan metninden çıkaracağı alanlar. Metinde olmayan alan boş (None) kalır."""
    marka: str | None = None
    seri: str | None = None
    model: str | None = None
    yil: int | None = None
    kilometre: int | None = None
    vites_tipi: str | None = None
    yakit_tipi: str | None = None
    kasa_tipi: str | None = None
    renk: str | None = None
    motor_hacmi: float | None = None
    motor_gucu: float | None = None
    degisen_sayisi: int | None = None
    boyali_sayisi: int | None = None


# Küçük modeller kuraldan çok örnekten öğrenir: talimata bir örnek ilan ve doğru çıktısı ekliyoruz
ORNEK_ILAN = "Galeriden 2019 Volkswagen Passat 1.6 TDI Highline, otomatik, dizel, 98.000 km, siyah, 120 hp. Boyasız, değişensiz."
ORNEK_CIKTI = {
    "marka": "Volkswagen", "seri": "Passat", "model": "1.6 TDI Highline", "yil": 2019,
    "kilometre": 98000, "vites_tipi": "Otomatik", "yakit_tipi": "Dizel", "kasa_tipi": None,
    "renk": "Siyah", "motor_hacmi": 1600, "motor_gucu": 120,
    "degisen_sayisi": 0, "boyali_sayisi": 0,
}

ILAN_TALIMATI = f"""Sen ikinci el araç ilanlarını okuyan bir asistansın.
Verilen ilan metninden araç bilgilerini çıkar ve JSON olarak döndür.

Kurallar:
- Sadece metinde açıkça yazan bilgileri doldur. Yazmayan alanı null bırak, asla tahmin etme.
- yil: metindeki 4 haneli model yılı, örneğin "2017" -> 2017.
- marka: "Renault", "Volkswagen", "Fiat" gibi. seri: "Clio", "Passat", "Egea" gibi.
- model: motor ve paket bilgisi, örneğin "1.5 dCi Joy" veya "1.6 TDI Highline".
- kilometre: tam sayı. "145 bin km" -> 145000, "85.000 km" -> 85000.
- vites_tipi: yalnızca "Düz", "Otomatik" veya "Yarı Otomatik". "manuel" -> "Düz".
- yakit_tipi: "Benzin", "Dizel", "LPG & Benzin", "Hibrit" veya "Elektrik".
- renk: ilk harfi büyük, örneğin "Beyaz", "Siyah", "Gri".
- motor_hacmi: cc cinsinden. "1.5" -> 1500, "1.6" -> 1600, "1461 cc" -> 1461.
- motor_gucu: beygir (HP) cinsinden sayı.
- "boyasız" veya "boya yok" -> boyali_sayisi 0. "değişensiz" veya "değişen yok" -> degisen_sayisi 0.
  "hatasız" -> ikisi de 0. "2 parça boyalı" -> boyali_sayisi 2.

Örnek ilan: {ORNEK_ILAN}
Örnek çıktı: {json.dumps(ORNEK_CIKTI, ensure_ascii=False)}
"""

RENKLER = ["Beyaz", "Siyah", "Gri", "Gümüş", "Kırmızı", "Mavi", "Lacivert",
           "Yeşil", "Sarı", "Turuncu", "Kahverengi", "Bej", "Bordo", "Füme", "Mor"]


def kurallarla_tamamla(metin: str, bilgi: IlandanBilgi) -> IlandanBilgi:
    """LLM'in atladığı kesin bilgileri düzenli ifadelerle (regex) tamamlar.
    Sadece boş kalan alanlara dokunur, LLM'in bulduklarını değiştirmez."""
    kucuk = metin.lower()

    if bilgi.yil is None:
        yil = re.search(r"\b(19[5-9]\d|20[0-2]\d)\b", metin)
        if yil:
            bilgi.yil = int(yil.group(1))

    if bilgi.degisen_sayisi is None and re.search(r"değişen\s*yok|değişensiz|hatasız", kucuk):
        bilgi.degisen_sayisi = 0

    if bilgi.boyali_sayisi is None and re.search(r"boya\s*yok|boyasız|hatasız", kucuk):
        bilgi.boyali_sayisi = 0

    if bilgi.renk is None:
        for renk in RENKLER:
            if renk.lower() in kucuk:
                bilgi.renk = renk
                break

    return bilgi


def ilandan_bilgi_cikar(metin: str) -> IlandanBilgi:
    """İlan metnini LLM'e verir, sonra kurallarla eksikleri tamamlar."""
    cevap = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": ILAN_TALIMATI},
            {"role": "user", "content": metin},
        ],
        # Modelin cevabını bu JSON şemasına uymaya zorlar
        format=IlandanBilgi.model_json_schema(),
        # 0 = her seferinde aynı, tutarlı cevap
        options={"temperature": 0},
    )
    bilgi = IlandanBilgi.model_validate_json(cevap.message.content)
    return kurallarla_tamamla(metin, bilgi)


def tahmini_acikla(arac: dict, sonuc: dict) -> str:
    """Makine öğrenmesi modelinin tahminini kullanıcıya sade bir dille açıklar."""
    istem = f"""Bir ikinci el araç için makine öğrenmesi modeli fiyat tahmini yaptı.

Araç bilgileri: {arac}
Tahmini fiyat: {sonuc['tahmini_fiyat']:,.0f} TL
Fiyat aralığı: {sonuc['alt_sinir']:,.0f} - {sonuc['ust_sinir']:,.0f} TL

Bu tahmini araç sahibine 3-4 cümleyle, Türkçe ve sade bir dille açıkla.
Aracın yaşının, kilometresinin ve boya/değişen durumunun fiyata genel etkisinden bahset.
Yukarıda verilmeyen hiçbir sayı uydurma.
Tahminin Haziran 2025 ilan fiyatlarına dayandığını belirt."""
    cevap = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": istem}],
        options={"temperature": 0.3},
    )
    return cevap.message.content.strip()