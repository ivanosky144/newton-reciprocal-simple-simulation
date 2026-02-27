import numpy as np
import matplotlib.pyplot as plt


class ReciprocalSimulator:

    def __init__(self, d, iterations=5):
        self.d = np.float64(d)
        self.iterations = iterations
        self.true_value = np.float64(1.0 / d)
        self.history = []

    def lookup_initial_guess(self):
        exponent = 0
        normalized = self.d

        while normalized > 2:
            normalized /= 2
            exponent += 1

        while normalized < 0.5:
            normalized *= 2
            exponent -= 1

        x0 = 1.5 - normalized
        x0 *= 2 ** (-exponent)

        return np.float64(x0)

    def run(self):

        x = self.lookup_initial_guess()
        self.history.clear()

        print("\n" + "=" * 100)
        print(f"TARGET d = {self.d:.6e}")
        print(f"Manual 1/d = {self.true_value:.16e}")
        print("=" * 100)

        print(f"{'Iter':<6}{'Newton Value':<30}{'Absolute Error':<25}{'Relative Error'}")
        print("-" * 100)

        for i in range(self.iterations + 1):

            abs_error = abs(x - self.true_value)
            rel_error = abs_error / abs(self.true_value)

            self.history.append(abs_error)

            print(f"{i:<6}"
                  f"{x:<30.16e}"
                  f"{abs_error:<25.3e}"
                  f"{rel_error:.3e}")

            x = x * (2.0 - self.d * x)

        print("=" * 100)

        self.plot_convergence()

    def plot_convergence(self):

        plt.figure()
        plt.semilogy(range(len(self.history)),
                     self.history,
                     marker='o')

        plt.title(f"Quadratic Convergence (d = {self.d:.2e})")
        plt.xlabel("Iteration")
        plt.ylabel("Absolute Error (log scale)")
        plt.grid(True)
        plt.show()

if __name__ == "__main__":

    targets = [
        5.0,
        12345.0,
        1_000_000.0,
        987654321.0,
        1e10
    ]

    iterations = 5

    for d in targets:
        simulator = ReciprocalSimulator(d, iterations)
        simulator.run()
