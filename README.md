# **Implementasi Transformer dari Nol dengan NumPy**

- Alexander Johan Pramudito
- 22/492990/TK/53976

Proyek ini adalah implementasi arsitektur Transformer _decoder-only_ (gaya GPT) dari nol hanya dengan menggunakan NumPy. Proyek ini dibuat sebagai tugas untuk mata kuliah Pemrosesan Bahasa Alami untuk mendemonstrasikan pemahaman mendalam tentang komponen-komponen inti Transformer.

## **Fitur Utama**

- **Implementasi Murni NumPy**: Tidak ada ketergantungan pada _library deep learning_ seperti TensorFlow atau PyTorch.

- **Arsitektur Modular**: Setiap komponen (Attention, FFN, Embedding) dibangun sebagai kelas terpisah untuk kemudahan pemahaman.

- **Positional Encoding Ganda**: Mendukung baik _Sinusoidal Positional Encoding_ klasik maupun _Rotary Position Embedding_ (RoPE) yang lebih modern.

- **Fitur Lanjutan**: Implementasi mencakup teknik optimisasi seperti _Weight Tying_.

- **Visualisasi Atensi**: Dilengkapi skrip untuk memvisualisasikan matriks perhatian, membantu memahami "apa yang dilihat" oleh model.

- **Notebook Demonstrasi**: Dilengkapi dengan _Jupyter Notebook_ yang interaktif untuk menguji setiap komponen dan menjalankan model secara keseluruhan.

## **Struktur Proyek**

.\
├── transformer_numpy.py    # Modul inti berisi kelas-kelas komponen Transformer\
├── demo.py                 # Berisi kelas SimpleTokenizer untuk tokenisasi\
├── visualization.py        # Fungsi untuk memvisualisasikan matriks atensi\
├── transformer_test.ipynb     # Notebook utama untuk pengujian, demo, dan visualisasi\
├── report.tex              # File sumber LaTeX untuk laporan proyek\
├── report.pdf              # Laporan akhir dalam format PDF\
└── README.md               # File ini

## **Instalasi**

Pastikan Python 3.x sudah terpasang. Hanya beberapa pustaka dasar yang perlu diinstal.

1. **Buat lingkungan virtual (opsional tapi direkomendasikan):**

   ```
   python -m venv venv
   source venv/bin/activate  # Di Windows, gunakan /venv/Scripts/Activate.ps1
   ```

2. **Instal dependensi:**
   ```
   pip install numpy
   ```

## **Cara Menjalankan**

Proyek ini dapat dijalankan menggunakan Visual Studio Code (direkomendasikan) atau Jupyter Lab.

### **Opsi 1: Visual Studio Code (Direkomendasikan)**

VS Code menawarkan pengalaman yang terintegrasi untuk mengedit file .py dan menjalankan notebook .ipynb.

1. **Clone repositori ini** dan buka folder proyek di VS Code.

2. **Instal Ekstensi**: Pastikan ekstensi [Python](https://marketplace.visualstudio.com/items?itemName=ms-python.python) dan [Jupyter](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter) dari Microsoft telah terinstal.

3. **Pilih Interpreter**: Buka transformer_test.ipynb. VS Code mungkin akan meminta untuk memilih kernel. Pilih interpreter Python dari lingkungan virtual yang telah dibuat (venv).

4. **Jalankan Sel Kode**: Setiap sel di dalam notebook dapat dijalankan seperti di Jupyter Lab.

### **Opsi 2: Jupyter Lab**

Ini adalah cara klasik untuk menjalankan file notebook.

1. **Clone repositori ini** dan navigasikan ke folder proyek di terminal.

2. **Aktifkan lingkungan virtual** jika sudah dibuat.

3. **Instal dependensi:**

   ```
   pip install jupyterlab
   ```

4. **Jalankan Jupyter Lab:**
   ```
   jupyter lab
   ```
