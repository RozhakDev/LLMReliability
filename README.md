# LLMReliability

**Analisis Reliabilitas LLM-as-a-Judge pada Variasi Prompt dan Posisi Jawaban dalam Bahasa Indonesia**

LLMReliability adalah proyek penelitian untuk menguji konsistensi Large Language Model (LLM) saat digunakan sebagai penilai otomatis (*judge*) pada respons berbahasa Indonesia.

## Fokus Penelitian

Fokus utama proyek ini adalah menguji konsistensi keputusan LLM terhadap preferensi manusia (*human preference*) dengan melihat dua masalah utama:

- **Position Bias:** Mengukur konsistensi keputusan *judge* saat urutan posisi jawaban ditukar (A-B menjadi B-A).
- **Prompt Sensitivity:** Mengukur stabilitas keputusan *judge* pada tiga variasi *prompt* dengan tujuan penilaian yang sama (P1, P2, dan P3).

## Dataset

- **davidanugraha/IndoPref** (Hugging Face)
- Jenis: **Human Preference / Pairwise**
- Sampel: 519 sampel unik lintas 10 domain (baris pertama tiap `original_id`).

## Alur Eksperimen

1. **Dataset Preparation:** Pengambilan 519 sampel unik dari IndoPref berdasarkan `original_id`.
2. **Experimental Setup:** Penyusunan variasi *prompt* (P1/P2/P3) dan urutan posisi jawaban (A-B/B-A).
3. **Inference:** Pengujian model `Qwen/Qwen3-32B` mode *non-thinking* (`bfloat16`) dengan *greedy decoding*.
4. **Statistical Analysis:** Perhitungan metrik kesepakatan (*agreement*) dan perubahan keputusan (*flip rate*) dari hasil inferensi.

## Metrik Evaluasi

Evaluasi model *judge* menggunakan metrik berikut:

- **Accuracy / Human Agreement**
- **Cohen's Kappa**
- **Position Consistency, Preference Flip Rate, & First-Position Preference Rate**
- **Prompt Consistency & Flip Rate**

Evaluasi dilakukan dengan membandingkan hasil antarvariasi *prompt* dan pertukaran posisi jawaban.

## Status

**Active Development** — Fokus saat ini pada penyiapan *environment*, penyusunan *notebook boilerplate* (`Qwen3/`), dan validasi sampel dataset awal.

## Lisensi

All Rights Reserved (Copyright 2026 Rozhak). Tidak diperbolehkan menyalin atau menggunakan ulang tanpa izin tertulis. Lihat [LICENSE](LICENSE).
