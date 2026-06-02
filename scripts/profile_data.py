import pandas as pd
import numpy as np

df = pd.read_csv('data/interactions.csv')
apps = pd.read_csv('data/apps.csv')
users = pd.read_csv('data/users.csv')

print("=== Dataset Stats ===")
print(f"Total interactions: {len(df):,}")
print(f"Unique users: {df['user_id'].nunique():,}")
print(f"Unique apps interacted: {df['app_id'].nunique():,}")
print(f"Total apps in catalog: {len(apps):,}")
print()

n_users = df['user_id'].nunique()
n_apps = df['app_id'].nunique()
unique_pairs = df.groupby(['user_id', 'app_id']).ngroups
sparsity = 1 - unique_pairs / (n_users * n_apps)
print(f"Matrix sparsity: {sparsity:.4%}")
print(f"Unique (user, app) pairs: {unique_pairs:,}")
print()

per_user = df.groupby('user_id').size()
print("=== Interactions per user ===")
print(per_user.describe().round(2))
print(f"Users with < 5 interactions: {(per_user < 5).sum():,} ({(per_user < 5).mean():.1%})")
print()

per_app = df.groupby('app_id').size()
print("=== Interactions per app ===")
print(per_app.describe().round(2))
print()

print("=== Event distribution ===")
print(df['event_name'].value_counts())
print()

print("=== App status distribution ===")
print(apps['status'].value_counts())
