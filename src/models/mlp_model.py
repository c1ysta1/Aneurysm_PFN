import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=[1024, 512, 256, 128], output_dim=2, dropout_rate=0.2):
        super(MLP, self).__init__()
        layers = []
        prev_dim = input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.LeakyReLU(0.1))
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.model = nn.Sequential(*layers)
        self._initialize_weights()
    def forward(self, x):
        return self.model(x)
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

class MLPTrainer:
    def __init__(self, device=None, epochs=200, batch_size=32, lr=0.0005, weight_decay=1e-5):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.MLP = MLP  

    def train_mlp(self, mlp, X_train, y_train):
        mlp.to(self.device)
        
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        class_counts = np.bincount(y_train)
        weight = torch.FloatTensor([1.0 / class_counts[0], 1.0 / class_counts[1]]).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=weight)
        optimizer = optim.AdamW(mlp.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

        mlp.train()
        best_loss = float('inf')
        for epoch in range(self.epochs):
            total_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = mlp(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            epoch_loss = total_loss / len(train_loader)
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{self.epochs}, Loss: {epoch_loss:.4f}")
            scheduler.step(epoch_loss)
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                try:
                    model_path = 'best_mlp_model.pth'
                    mlp.cpu()
                    torch.save(mlp.state_dict(), model_path)
                    mlp.to(self.device)
                except Exception as e:
                    model_path = 'model.pth'
                    mlp.cpu()
                    torch.save(mlp.state_dict(), model_path)
                    mlp.to(self.device)

        return mlp

    def predict(self, mlp, X_test):
        mlp.eval()
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        with torch.no_grad():
            outputs = mlp(X_test_tensor).cpu().numpy()
        return outputs
    def predict_proba(self, mlp, X_test):
        """获取概率预测"""
        mlp.eval()
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        with torch.no_grad():
            outputs = mlp(X_test_tensor)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
        return probabilities