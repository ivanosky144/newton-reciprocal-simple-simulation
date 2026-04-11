import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

class ReciprocalSimulator:
    """
    Simulator Pembagian Division-Free menggunakan Newton-Raphson.
    Struktur kode mengikuti metodologi: Normalisasi -> Initial Guess -> Iterasi -> Denormalisasi.
    """
    def __init__(self, d, iterations=5):
        self.d = np.float64(d)
        self.iterations = iterations
        self.true_value = 1.0 / self.d
        self.history = []

    def run_simulation(self):
        # --- TAHAP 1: NORMALISASI (Slide 8) ---
        # Memisahkan d menjadi mantissa m [0.5, 1) dan eksponen e
        m, e = np.frexp(self.d)
        
        # --- TAHAP 2: INITIAL GUESS (Slide 9) ---
        # Menggunakan Aproksimasi Taylor Orde-1: x0 = 2 - m
        x = np.float64(2.0 - m)
        
        self.history.clear()
        print(f"\n[ SIMULASI INPUT: {self.d:.2e} ]")
        print(f"Normalisasi: Mantissa (m) = {m:.4f}, Eksponen (e) = {e}")
        print("-" * 90)
        print(f"{'Iter':<6} | {'Mantissa Estimate':<25} | {'Abs Error':<20} | {'Rel Error'}")
        print("-" * 90)

        # --- TAHAP 3: ITERASI NEWTON-RAPHSON (Slide 10) ---
        # Iterasi dilakukan pada mantissa (m) agar angka tetap stabil di sekitar 1.0
        for i in range(self.iterations + 1):
            target_m = 1.0 / m
            abs_error = abs(x - target_m)
            rel_error = abs_error / target_m
            self.history.append(abs_error)

            print(f"{i:<6} | {x:<25.16f} | {abs_error:<20.3e} | {rel_error:.3e}")

            # Rumus Division-Free: x = x(2 - mx)
            x = x * (2.0 - m * x)

        # --- TAHAP 4: DENORMALISASI ---
        # Mengembalikan hasil ke skala asli: (1/m) * 2^-e
        final_res = x * (2.0**-e)
        
        print("-" * 90)
        print(f"Hasil Akhir (Simulasi) : {final_res:.16e}")
        print(f"Hasil Standar (Python) : {self.true_value:.16e}")
        print(f"Final Absolute Error   : {abs(final_res - self.true_value):.3e}")
        
        return self.history

    def plot_convergence(self, all_histories):
        plt.figure(figsize=(10, 6))
        for d_val, hist in all_histories.items():
            plt.semilogy(range(len(hist)), hist, marker='o', label=f'd = {d_val}')

        plt.title("Analisis Konvergensi Kuadratik Newton-Raphson", fontsize=14)
        plt.xlabel("Iterasi (n)", fontsize=12)
        plt.ylabel("Galat Absolut (Skala Log)", fontsize=12)
        plt.grid(True, which="both", ls="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Sampel Input yang Lebih Representatif:
    # 1. Konstanta Fisika (Kecepatan Cahaya)
    # 2. Angka Astronomis
    # 3. Angka Mikroskopis
    # 4. Angka Irrasional (Pi)
    sample_inputs = [299792458, 1.5e15, 1e-12, np.pi]
    
    all_results = {}
    sim = None
    
    for val in sample_inputs:
        sim = ReciprocalSimulator(val)
        history = sim.run_simulation()
        all_results[f"{val:.1e}"] = history
    
    if sim:
        sim.plot_convergence(all_results)