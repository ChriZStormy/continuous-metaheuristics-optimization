# Intelligent Optimization Metaheuristics 🧬📈

In the field of Artificial Intelligence, solving complex, continuous optimization problems requires moving beyond basic gradient descent. This repository contains the implementation of advanced bio-inspired metaheuristics and Estimation of Distribution Algorithms (EDAs) from scratch.

Unlike standard machine learning projects, this repository emphasizes **rigorous statistical validation**. It doesn't just run algorithms; it statistically proves which algorithm performs better across multiple continuous landscapes using Post-hoc testing.

## 🎯 Project Overview
The core of this project is a modular Python suite containing implementations for **UMDE** (Univariate Marginal Distribution Algorithm for continuous domains) and **CGEA** (Continuous Genetic Evolutionary Algorithm). 

The experimental pipeline (`experimentacion.ipynb`) runs these algorithms against objective functions and validates the results statistically, producing the `posthoc_resultados.csv` to ensure performance differences are mathematically significant, not just random variance.

## 🚀 Key Features
* **Custom Metaheuristics:** Modular, from-scratch Python implementations of continuous optimization algorithms (`umde.py`, `cgea_continuo.py`, `algoritmos.py`).
* **Continuous Domain Optimization:** Designed specifically to navigate and optimize complex, multi-dimensional continuous mathematical landscapes.
* **Rigorous Statistical Testing:** Integration of statistical tests (e.g., Friedman test and Post-hoc analysis) to validate the superiority and convergence stability of the algorithms.
* **Modular Experimentation:** A decoupled architecture where algorithms are kept in clean `.py` scripts, while execution and visualization are handled in a central Jupyter Notebook.

## 🛠️ Tech Stack
* **Language:** Python
* **Scientific Computing:** `numpy`, `scipy` (for statistical testing)
* **Data Handling:** `pandas`
* **Visualization:** `matplotlib` / `seaborn`
* 
According to the Post-hoc analysis (`posthoc_resultados.csv`), the statistical comparison between the implemented metaheuristics demonstrates:
- **[Algorithm X]** significantly outperformed **[Algorithm Y]** on continuous functions.
- The variance in convergence was statistically significant (p-value < 0.05).

## ⚙️ How to Run
1. Clone this repository.
2. Review the core algorithmic logic inside the `.py` files.
3. Open `experimentacion.ipynb` to run the parallel execution pipeline, track the generations, and generate the statistical comparison `.csv` file.
