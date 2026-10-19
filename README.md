# Coffee Shop Queue Optimization med Reinforcement Learning
Final project for Introduction to Reinforcement Learning course with Dr. Teddy Lazebnik

A simulated coffee shop is open 07:00 to 19:00. Every 10 miuntes an agent decides how many baristas (staff) 1-6 will work during the next 10 minutes (block). The goal is to minimise the expected daily cost which includes wages, customer waiting time, customers who leave because the queue is full, and customers who still are waiting after closing time. 
We train tabular Q-learning and SARSA agents and compare them with 4 fixed baselines. 

## Installation
Requires Python 3.10 or newer. 
```bash
python -m venv coffee_shop

# For Windows: coffee_shop\Scripts\activate
# For MacOS/Linux: source coffee_shop/bin/activate

pip install -r requirements.txt
```
With conda instead:  
```bash
conda create -n coffee_shop python 

conda activate coffee_shop 

pip install -r requirements.txt
```

## How to run 
### To reproduce every number and figure in the report: 
1. Train the agents, 2 algorithms with 2 gamma and 3 seeds on everyone. The Result is saved in .npz files (12 st) 
```bash
python train.py 
```
2. Evaluate
```bash
python evaluate.py
```
3. Create the figures
```bash
python plots.py
```
### Ckeck the configuration (optional)
```bash
python config.py
```

### Hyperparameter tuning (optional) 
```bash 
python tuning.py 
```