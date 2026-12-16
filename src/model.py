from torch import nn

# Architecture copied from the supplied Milestone 2 notebook.
class FraudMLP(nn.Module):
    def __init__(self, input_dim, hidden=64, dropout=0.2):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(input_dim,hidden),nn.ReLU(),nn.Dropout(dropout),
                               nn.Linear(hidden,hidden//2),nn.ReLU(),nn.Dropout(dropout),
                               nn.Linear(hidden//2,1))
    def forward(self,x):return self.net(x).squeeze(1)

