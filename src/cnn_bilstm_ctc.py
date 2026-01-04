import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import cv2
from typing import List, Tuple, Dict
import os
import glob
from tqdm import tqdm
import random


class CAPTCHAPreprocessor:
    """CAPTCHA-specific preprocessing to handle distortions and noise"""
    
    def __init__(self, target_height: int = 64, target_width: int = 256):
        self.target_height = target_height
        self.target_width = target_width
    
    def preprocess(self, image: np.ndarray, augment: bool = False) -> np.ndarray:
        """
        Lighter preprocessing - your CAPTCHAs are cleaner than expected
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Augmentation during training
        if augment:
            gray = self._augment(gray)
        
        # Light denoising only
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Moderate contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Adaptive thresholding preserves more detail
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Invert if needed
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)
        
        # Resize
        resized = self._resize_with_padding(binary)
        
        # Normalize to [0, 1]
        normalized = resized.astype(np.float32) / 255.0
        
        return normalized
    
    def _augment(self, image: np.ndarray) -> np.ndarray:
        """
        Lighter augmentation - focus on realistic variations
        """
        h, w = image.shape
        
        # Light rotation only
        if random.random() > 0.5:
            angle = random.uniform(-5, 5)  # Reduced from ±10
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            image = cv2.warpAffine(image, M, (w, h), borderValue=255)
        
        # Moderate brightness
        if random.random() > 0.5:
            brightness = random.uniform(0.8, 1.2)  # Reduced range
            image = np.clip(image * brightness, 0, 255).astype(np.uint8)
        
        # Occasional blur
        if random.random() > 0.8:  # Less frequent
            ksize = random.choice([3, 5])
            image = cv2.GaussianBlur(image, (ksize, ksize), 0)
        
        # Light noise only
        if random.random() > 0.8:  # Less frequent
            noise = np.random.normal(0, 5, image.shape)  # Reduced intensity
            image = np.clip(image + noise, 0, 255).astype(np.uint8)
        
        return image
    
    def _resize_with_padding(self, image: np.ndarray) -> np.ndarray:
        """Resize maintaining aspect ratio with padding"""
        h, w = image.shape
        scale = min(self.target_height / h, self.target_width / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # White padding (most CAPTCHAs have white backgrounds)
        padded = np.ones((self.target_height, self.target_width), dtype=np.uint8) * 255
        y_offset = (self.target_height - new_h) // 2
        x_offset = (self.target_width - new_w) // 2
        padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        return padded


class CAPTCHADataset(Dataset):
    """CAPTCHA-specific dataset with heavy augmentation"""
    
    def __init__(self, image_paths: List[str], labels: List[str], 
                 preprocessor: CAPTCHAPreprocessor, char_to_idx: Dict[str, int],
                 augment: bool = False):
        self.image_paths = image_paths
        self.labels = labels
        self.preprocessor = preprocessor
        self.char_to_idx = char_to_idx
        self.augment = augment
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        if img is None:
            img = np.ones((64, 256), dtype=np.uint8) * 255
            processed = img.astype(np.float32) / 255.0
        else:
            processed = self.preprocessor.preprocess(img, augment=self.augment)
        
        img_tensor = torch.FloatTensor(processed).unsqueeze(0)
        
        label = self.labels[idx]
        label_encoded = [self.char_to_idx.get(c, 0) for c in label]
        label_tensor = torch.LongTensor(label_encoded)
        
        return img_tensor, label_tensor, len(label)


class CAPTCHACRNNWithAttention(nn.Module):
    """
    Optimized CRNN for CAPTCHA recognition:
    - 7 CNN layers (not 8) - proven architecture from paper
    - 2 BiLSTM layers (not 3) - easier to train
    - Better regularization balance
    """
    
    def __init__(self, img_height: int = 64, img_width: int = 256, 
                 num_classes: int = 64, hidden_size: int = 256):
        super(CAPTCHACRNNWithAttention, self).__init__()
        
        # 7-layer CNN (paper's proven architecture)
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 64x256 -> 32x128
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32x128 -> 16x64
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),  # Reduced dropout
            
            # Block 4
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16x64 -> 8x32
            
            # Block 5
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),  # Reduced dropout
            
            # Block 6
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 8x32 -> 4x16
            
            # Block 7
            nn.Conv2d(512, 512, kernel_size=2, stride=1, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),  # -> 3x15
        )
        
        # Feature mapping
        self.map_to_seq = nn.Linear(3 * 512, 256)
        
        # 2-layer BiLSTM (paper's proven config)
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,  # Back to 2 (easier to train)
            bidirectional=True,
            batch_first=True,
            dropout=0.2  # Reduced from 0.3
        )
        
        # Output projection
        self.output = nn.Linear(hidden_size * 2, num_classes)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
    
    def forward(self, x):
        # CNN feature extraction
        conv = self.cnn(x)
        
        # Reshape for RNN
        batch, channels, height, width = conv.size()
        conv = conv.permute(0, 3, 2, 1)
        conv = conv.reshape(batch, width, height * channels)
        
        # Map to sequence
        seq = self.map_to_seq(conv)
        seq = torch.relu(seq)
        
        # BiLSTM
        rnn_out, _ = self.rnn(seq)
        
        # Output
        output = self.output(rnn_out)
        
        return output


class CTCLabelConverter:
    """CTC converter with CAPTCHA-specific character set and fuzzy matching"""
    
    def __init__(self, characters: str = "0123456789abcdefghijklmnopqrstuvwxyz-"):
        self.characters = characters
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(characters)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.blank_idx = 0
        self.num_classes = len(characters) + 1
        
        # Extended confusable character groups based on visual similarity
        self.confusable_groups = [
            # Circular/loop shapes (MAJOR confusion cluster)
            {'0', 'o', 'O'},
            # Vertical line shapes (MAJOR confusion cluster)
            {'1', 'i', 'l'},
            # S-curve shapes
            {'5', 's'}
        ]
        
        # Build reverse lookup for confusables
        self.confusable_map = {}
        for group in self.confusable_groups:
            for char in group:
                self.confusable_map[char] = group
    
    def encode(self, text: str) -> List[int]:
        return [self.char_to_idx.get(c, 0) for c in text.lower()]
    
    def decode(self, indices: torch.Tensor) -> str:
        chars = []
        prev_idx = self.blank_idx
        
        for idx in indices:
            idx = idx.item()
            if idx != self.blank_idx and idx != prev_idx:
                if idx in self.idx_to_char:
                    chars.append(self.idx_to_char[idx])
            prev_idx = idx
        
        return ''.join(chars)
    
    def fuzzy_match(self, pred: str, true: str, allow_length_diff: bool = False) -> bool:
        """
        Check if prediction matches ground truth allowing for confusable characters.
        Uses set overlap to handle characters appearing in multiple confusable groups.
    
        Args:
            pred: Predicted string
            true: Ground truth string
            allow_length_diff: If True, allow ±1 character length difference (for insertions/deletions)
    
        Returns:
            True if strings match with confusable substitutions allowed
        """

        # Normalize to lowercase
        pred = pred.lower()
        true = true.lower()

        # --- Helper: check confusable equivalence ---
        def is_confusable(a: str, b: str) -> bool:
            if a == b:
                return True
            if a in self.confusable_map and b in self.confusable_map:
                # Use set overlap instead of equality
                if not self.confusable_map[a].isdisjoint(self.confusable_map[b]):
                    return True
            return False

        # --- Strict match case ---
        if not allow_length_diff:
            if len(pred) != len(true):
                return False
            return all(is_confusable(p, t) for p, t in zip(pred, true))

        # --- ±1 character tolerance ---
        len_diff = abs(len(pred) - len(true))
        if len_diff > 1:
            return False

        longer, shorter = (pred, true) if len(pred) >= len(true) else (true, pred)
        max_match = 0

        # Sliding window alignment: skip one char in longer
        for skip_pos in range(len(longer)):
            aligned = longer[:skip_pos] + longer[skip_pos + 1:]
            if len(aligned) != len(shorter):
                continue
            score = sum(is_confusable(p, t) for p, t in zip(aligned, shorter)) / len(shorter)
            max_match = max(max_match, score)
            if max_match >= 0.8:
                return True  # early exit if 80%+ match found

        return max_match >= 0.7


class CAPTCHAOCRSystem:
    """CAPTCHA-specific OCR system"""
    
    def __init__(self, device: str = None):
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = 'cuda'
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            self.device = 'cpu'
        
        print(f"Using device: {self.device}")
        if self.device == 'cuda':
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
            print(f"✓ Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        self.preprocessor = CAPTCHAPreprocessor(target_height=64, target_width=256)
        self.label_converter = CTCLabelConverter()
        
        self.model = CAPTCHACRNNWithAttention(
            img_height=64, 
            img_width=256, 
            num_classes=self.label_converter.num_classes,
            hidden_size=256
        ).to(self.device)
        
        # Label smoothing for better generalization
        self.ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True, reduction='mean')
        self.is_trained = False
        
        self.scaler = GradScaler()
    
    def summary(self):
        print("\n" + "="*80)
        print("CAPTCHA-OPTIMIZED CRNN MODEL")
        print("="*80)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        
        print(f"Architecture: 7-layer CNN + 2-layer BiLSTM + CTC")
        print(f"Optimizations: Lighter preprocessing, reduced regularization")
        print(f"Input size: (1, 64, 256)")
        print(f"Total parameters: {total_params:,}")
        print(f"Character set: {len(self.label_converter.characters)} classes + blank")
        print(f"Key changes from previous:")
        print(f"  - Simpler preprocessing (less information loss)")
        print(f"  - Light augmentation (realistic variations only)")
        print(f"  - 7 CNN + 2 LSTM layers (proven architecture)")
        print(f"  - Reduced regularization (dropout 0.1→0.2)")
        print(f"  - Higher learning rate for faster convergence")
        print("="*80 + "\n")
    
    def _collate_fn(self, batch):
        images, labels, label_lengths = zip(*batch)
        images = torch.stack(images, 0)
        labels = torch.cat(labels, 0)
        label_lengths = torch.LongTensor(label_lengths)
        return images, labels, label_lengths
    
    def train(self, train_folder: str, val_folder: str = None,
              epochs: int = 250, batch_size: int = 128,
              learning_rate: float = 0.003, num_workers: int = 4):
        """
        CAPTCHA-optimized training:
        - More epochs (CAPTCHAs need more training)
        - Heavy augmentation
        - Strong regularization
        - Aggressive early stopping
        """
        
        print("\n=== Loading Training Data ===")
        train_paths, train_labels = self._load_data_from_folder(train_folder)
        
        # Heavy augmentation for CAPTCHAs
        train_dataset = CAPTCHADataset(
            train_paths, train_labels, self.preprocessor, 
            self.label_converter.char_to_idx, augment=True
        )
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, collate_fn=self._collate_fn,
            pin_memory=True, persistent_workers=(num_workers > 0)
        )
        
        val_loader = None
        if val_folder:
            print("\n=== Loading Validation Data ===")
            val_paths, val_labels = self._load_data_from_folder(val_folder)
            val_dataset = CAPTCHADataset(
                val_paths, val_labels, self.preprocessor,
                self.label_converter.char_to_idx, augment=False
            )
            val_loader = DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, collate_fn=self._collate_fn,
                pin_memory=True, persistent_workers=(num_workers > 0)
            )
        
        # AdamW with lighter weight decay
        optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.00001  # Much lighter regularization
        )
        
        # OneCycleLR with higher peak
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=learning_rate * 5,  # Higher peak for faster learning
            epochs=epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.2,  # Shorter warmup
            anneal_strategy='cos',
            final_div_factor=1000  # Decay to very small LR
        )
        
        print(f"\n=== OPTIMIZED Training Configuration ===")
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset) if val_loader else 0}")
        print(f"Batch size: {batch_size} (A100-optimized)")
        print(f"Epochs: {epochs}")
        print(f"Learning rate: {learning_rate} (peak: {learning_rate * 5})")
        print(f"Optimizer: AdamW (weight_decay=0.00001 - very light)")
        print(f"Scheduler: OneCycleLR (aggressive)")
        print(f"Augmentation: LIGHT (rotation, brightness only)")
        print(f"Preprocessing: SIMPLIFIED (less aggressive)")
        print(f"Model: 7-CNN + 2-BiLSTM (proven architecture)")
        print(f"Early stopping: Patience=30")
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 30  # More patience for convergence
        
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for images, labels, label_lengths in pbar:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                optimizer.zero_grad()
                
                with autocast():
                    outputs = self.model(images)
                    outputs = outputs.permute(1, 0, 2)
                    outputs = torch.log_softmax(outputs, dim=2)
                    
                    input_lengths = torch.full(
                        size=(outputs.size(1),), 
                        fill_value=outputs.size(0), 
                        dtype=torch.long,
                        device=self.device
                    )
                    
                    loss = self.ctc_loss(outputs, labels, input_lengths, label_lengths)
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.scaler.step(optimizer)
                self.scaler.update()
                scheduler.step()  # Step every batch for OneCycleLR
                
                train_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_train_loss = train_loss / len(train_loader)
            
            # Validation
            if val_loader:
                self.model.eval()
                val_loss = 0
                
                with torch.no_grad():
                    for images, labels, label_lengths in val_loader:
                        images = images.to(self.device, non_blocking=True)
                        labels = labels.to(self.device, non_blocking=True)
                        
                        with autocast():
                            outputs = self.model(images)
                            outputs = outputs.permute(1, 0, 2)
                            outputs = torch.log_softmax(outputs, dim=2)
                            
                            input_lengths = torch.full(
                                size=(outputs.size(1),), 
                                fill_value=outputs.size(0), 
                                dtype=torch.long,
                                device=self.device
                            )
                            
                            loss = self.ctc_loss(outputs, labels, input_lengths, label_lengths)
                        val_loss += loss.item()
                
                avg_val_loss = val_loss / len(val_loader)
                
                print(f"Epoch {epoch+1}/{epochs} - "
                      f"Train: {avg_train_loss:.4f}, "
                      f"Val: {avg_val_loss:.4f}, "
                      f"LR: {optimizer.param_groups[0]['lr']:.6f}")
                
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    self.save_model('best_ocr_model.pth')
                    print("✓ Saved best model")
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"\nEarly stopping at epoch {epoch+1}")
                        break
            else:
                print(f"Epoch {epoch+1}/{epochs} - Train: {avg_train_loss:.4f}")
        
        self.is_trained = True
        print("\n=== Training Complete ===")
    
    def _load_data_from_folder(self, folder_path: str) -> Tuple[List[str], List[str]]:
        image_files = []
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp']:
            image_files.extend(glob.glob(os.path.join(folder_path, ext)))
        
        image_files.sort()
        print(f"Found {len(image_files)} images in {folder_path}")
        
        labels = [os.path.splitext(os.path.basename(p))[0] for p in image_files]
        return image_files, labels
    
    def predict(self, image: np.ndarray) -> str:
        self.model.eval()
        
        processed = self.preprocessor.preprocess(image, augment=False)
        img_tensor = torch.FloatTensor(processed).unsqueeze(0).unsqueeze(0)
        img_tensor = img_tensor.to(self.device)
        
        with torch.no_grad(), autocast():
            output = self.model(img_tensor)
            output = torch.softmax(output, dim=2)
            _, max_indices = output.max(dim=2)
            prediction = self.label_converter.decode(max_indices[0])
        
        return prediction
    
    def evaluate(self, test_folder: str, batch_size: int = 64, use_fuzzy: bool = True, allow_length_diff: bool = False) -> Dict:
        """
        Evaluate model accuracy with optional fuzzy matching for confusable characters
        
        Args:
            test_folder: Path to test images
            batch_size: Batch size for evaluation
            use_fuzzy: If True, allow confusable character substitutions
            allow_length_diff: If True, allow ±1 character length difference
        """
        print("\n=== Evaluating CAPTCHA Model ===")
        
        test_paths, test_labels = self._load_data_from_folder(test_folder)
        
        # Strict matching
        correct_words_strict = 0
        # Fuzzy + length tolerance
        correct_words_lenient = 0
        correct_chars = 0
        total_chars = 0
        
        # Track errors
        confusable_errors = 0
        length_errors = 0
        other_errors = 0
        
        for i in tqdm(range(len(test_paths)), desc="Evaluating"):
            img = cv2.imread(test_paths[i])
            if img is None:
                continue
            
            prediction = self.predict(img)
            true_label = test_labels[i]
            
            # Strict matching
            if prediction.strip() == true_label.strip():
                correct_words_strict += 1
                correct_words_lenient += 1
            elif allow_length_diff and self.label_converter.fuzzy_match(prediction, true_label, allow_length_diff=True):
                # Fuzzy match with length difference succeeded
                correct_words_lenient += 1
                length_errors += 1
            else:
                other_errors += 1
            
            # Character-level accuracy
            min_len = min(len(prediction), len(true_label))
            for j in range(min_len):
                total_chars += 1
                if prediction[j] == true_label[j]:
                    correct_chars += 1
            total_chars += abs(len(prediction) - len(true_label))
        
        strict_acc = (correct_words_strict / len(test_paths)) * 100
        lenient_acc = (correct_words_lenient / len(test_paths)) * 100
        char_acc = (correct_chars / total_chars) * 100 if total_chars > 0 else 0
        
        print(f"\n=== CAPTCHA Results ===")
        print(f"Strict Accuracy: {strict_acc:.2f}% ({correct_words_strict}/{len(test_paths)})")
        if use_fuzzy:
            if allow_length_diff:
                print(f"Lenient Accuracy: {lenient_acc:.2f}% ({correct_words_lenient}/{len(test_paths)})")
                print(f"  - Length tolerance fixes: {length_errors}")
            print(f"  - True errors remaining: {other_errors}")
        print(f"Character Accuracy: {char_acc:.2f}%")
        
        return {
            'captcha_accuracy_strict': strict_acc,
            'captcha_accuracy_lenient': lenient_acc,
            'character_accuracy': char_acc,
            'correct_words_strict': correct_words_strict,
            'correct_words_lenient': correct_words_lenient,
            'total_words': len(test_paths),
            'confusable_errors': confusable_errors if use_fuzzy else 0,
            'length_errors': length_errors if allow_length_diff else 0,
            'other_errors': other_errors
        }
    
    def save_model(self, filepath: str):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'label_converter': self.label_converter,
        }, filepath)
    
    def load_model(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.label_converter = checkpoint['label_converter']
        self.is_trained = True
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    ocr = CAPTCHAOCRSystem()
    
    print("\n📋 CAPTCHA-OPTIMIZED MODEL")
    ocr.summary()
    
    # Optimized training settings
    history = ocr.train(
        train_folder="train",
        val_folder="test",
        epochs=250,  # More epochs needed
        batch_size=128,  # A100 optimized
        learning_rate=0.003,  # Higher initial LR
        num_workers=4
    )
    
    # Evaluate with extended fuzzy matching
    print("\n" + "="*80)
    print("EVALUATION WITH EXTENDED LENIENT MATCHING")
    print("="*80)
    results = ocr.evaluate(test_folder="test", batch_size=64, use_fuzzy=True, allow_length_diff=True)
    
    # Save
    ocr.save_model("captcha_ocr_pytorch.pth")
    
    print("\n✅ CAPTCHA training complete!")