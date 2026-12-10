"""The computation autoencoder (paper, §4.3): encodes a computation's expression sequence into a fixed-size
embedding that becomes part of the program representation. Pretrained on 1.5M synthetic programs; the checkpoint is
checkpoints/autoencoder/computation_ae.pt and is always used in eval mode.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from tqdm.auto import tqdm

class PositionalEncoding(nn.Module):
    def __init__(self,
                 emb_size: int,
                 dropout: float,
                 maxlen: int = 5000):
        assert emb_size % 2 == 0
        super(PositionalEncoding, self).__init__()
        den = torch.exp(- torch.arange(0, emb_size, 2)* math.log(10000) / emb_size)
        pos = torch.arange(0, maxlen).reshape(maxlen, 1)
        pos_embedding = torch.zeros((maxlen, emb_size))
        pos_embedding[:, 0::2] = torch.sin(pos * den)
        pos_embedding[:, 1::2] = torch.cos(pos * den)
        pos_embedding = pos_embedding.unsqueeze(-2)

        self.dropout = nn.Dropout(dropout)
        self.register_buffer('pos_embedding', pos_embedding)

    def forward(self, token_embedding: torch.Tensor):
        return self.dropout(token_embedding + self.pos_embedding[:token_embedding.size(0), :])
    
class comp_autoencoder_mean(nn.Module):
    def __init__(self, input_size, embed_size, num_heads, num_layers, device=None):
        super().__init__()
        self.inputLin = nn.Linear(input_size, embed_size)
        self.transformerEncoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(embed_size, nhead=num_heads), num_layers=num_layers)
        self.transformerDecoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(embed_size, nhead=num_heads), num_layers=num_layers)
        self.outputLin = nn.Linear(embed_size, input_size)
        self.start_token = torch.nn.Parameter(torch.randn(1, 1, input_size))
        # self.cls_token = torch.nn.Parameter(torch.randn(1, 1, input_size))
        self.pe = PositionalEncoding(embed_size, 0, maxlen=85)
        self.device = device if device else "cpu"
        self.to(self.device)
        # self.decoder_tgt_mask = 

    def forward(self, input_seq, padding_mask):  # input shape seq_len,batch,features
        #options to try,
            #attention pooling
            #concat the starttok from the begining and apply pe to it
        embedded_input = self.inputLin(input_seq)
        pe_embbeded_input = self.pe(embedded_input)
        embbed_start_tok = self.inputLin(self.start_token)
        encoded_seq = self.transformerEncoder(pe_embbeded_input, src_key_padding_mask = padding_mask)
        # mean_encoded_seq = torch.mean(encoded_seq, 0, keepdim=True)
        #compute masked mean
        reshaped_neg_mask = ~padding_mask.permute(1,0).unsqueeze(-1)
        mean_encoded_seq = ((encoded_seq * reshaped_neg_mask).sum(dim=0) / reshaped_neg_mask.sum(dim=0)).unsqueeze(0)
        #shift right the padding mask
        shifted_padding_mask = torch.cat([torch.full((padding_mask.shape[0],1), False, device = self.device), padding_mask[:,:-1]], dim = 1)
        decoded_seq = self.transformerDecoder(tgt=torch.cat([embbed_start_tok.expand((-1,embedded_input.shape[1],-1)), pe_embbeded_input[:-1, :, :]]), 
                                              memory=mean_encoded_seq, 
                                              tgt_mask=nn.Transformer.generate_square_subsequent_mask(embedded_input.shape[0], device = self.device),
                                              tgt_key_padding_mask = shifted_padding_mask,
                                              tgt_is_causal = True)
        output = self.outputLin(decoded_seq)
        return output

    def get_mean_encoded_seq(self, input_seq): # input_seq (seq_len, 1, nb_features)
        embedded_input = self.inputLin(input_seq)
        pe_embbeded_input = self.pe(embedded_input)
        # embbed_start_tok = self.inputLin(self.start_token)
        encoded_seq = self.transformerEncoder(pe_embbeded_input)
        mean_encoded_seq = torch.mean(encoded_seq, 0, keepdim=True)
        # compute masked mean
        # reshaped_neg_mask = ~padding_mask.permute(1,0).unsqueeze(-1)
        # mean_encoded_seq = ((encoded_seq * reshaped_neg_mask).sum(dim=0) / reshaped_neg_mask.sum(dim=0)).unsqueeze(0)
        return mean_encoded_seq # (1, 1, nb_features)
    def get_mean_encoded_seq_batched(self, input_seq, padding_mask=None):
        """
        input_seq: (seq_len, batch, features)
        padding_mask: (batch, seq_len) with True = padded
        returns: (1, batch, embed_size)
        """
        embedded_input = self.inputLin(input_seq)
        pe_embedded_input = self.pe(embedded_input)

        if padding_mask is None:
            encoded_seq = self.transformerEncoder(pe_embedded_input)
            return encoded_seq.mean(dim=0, keepdim=True)

        encoded_seq = self.transformerEncoder(
            pe_embedded_input,
            src_key_padding_mask=padding_mask
        )

        # valid mask: (seq_len, batch, 1)
        valid_mask = (~padding_mask).transpose(0, 1).unsqueeze(-1).to(encoded_seq.dtype)

        summed = (encoded_seq * valid_mask).sum(dim=0, keepdim=True)
        denom = valid_mask.sum(dim=0, keepdim=True).clamp_min(1.0)
        mean_encoded_seq = summed / denom
        return mean_encoded_seq
        
    def predict_next(self, mean_encoded_seq, prev_tokens): # mean_encoded_seq (1, 1, nb_features), prev_tokens (prev_seq_len, 1, nb_features)
        embedded_prev_tokens = self.inputLin(prev_tokens)
        pe_embedded_prev_tokens = self.pe(embedded_prev_tokens)
        embbed_start_tok = self.inputLin(self.start_token)
        # encoded_seq = self.transformerEncoder(pe_embbeded_input, src_key_padding_mask = padding_mask)
        # # mean_encoded_seq = torch.mean(encoded_seq, 0, keepdim=True)
        # #compute masked mean
        # reshaped_neg_mask = ~padding_mask.permute(1,0).unsqueeze(-1)
        # mean_encoded_seq = ((encoded_seq * reshaped_neg_mask).sum(dim=0) / reshaped_neg_mask.sum(dim=0)).unsqueeze(0)
        # #shift right the padding mask
        # shifted_padding_mask = torch.cat([torch.full((padding_mask.shape[0],1), False).to(device), padding_mask[:,:-1]], dim = 1)
        decoded_seq = self.transformerDecoder(tgt=torch.cat([embbed_start_tok, pe_embedded_prev_tokens], dim = 0), 
                                              memory=mean_encoded_seq, 
                                              tgt_mask=nn.Transformer.generate_square_subsequent_mask(embedded_prev_tokens.shape[0]).to(self.device),
                                              # tgt_key_padding_mask = shifted_padding_mask,
                                              tgt_is_causal = True)
        output = self.outputLin(decoded_seq)
        return output
    
def masked_MSE(inputs, targets, mask):
    reshaped_neg_mask = ~mask.permute(1,0).unsqueeze(-1)
    loss = F.mse_loss(inputs, targets, reduction='none')
    loss = (loss * reshaped_neg_mask.float()).sum() # gives sum over unmasked elements
    non_zero_elements = reshaped_neg_mask.sum()
    mse_loss_val = loss / non_zero_elements
    return mse_loss_val

def non_masked_MSE(inputs, targets, mask):
    loss = F.mse_loss(inputs, targets, reduction='mean')
    return loss

def pos_acc(inputs, targets, mask=None, non_zero_only=False, atol = 1e-02, rtol=0):
    inputs = inputs.float()
    targets = targets.float()
    
    curr_mask = torch.full_like(targets, True, dtype=torch.bool)
    if mask is not None:
        reshaped_neg_mask = ~mask.permute(1,0).unsqueeze(-1)
        curr_mask = curr_mask * reshaped_neg_mask
        
    if non_zero_only:
        curr_mask = curr_mask * (targets != 0)
        
    nb_pos = curr_mask.sum()
    nb_accurate = ((torch.isclose(inputs, targets, atol=atol, rtol=rtol)) * curr_mask).sum()
    
    return nb_accurate / nb_pos
    
def batch_expression_sequences(expression_sequences, expression_origins, batch_size, device):  # batches the expression sequences, pads them, and return batched padded tensors and padding masks
    batches = []
    origins_batches = []
    padding_masks = []
    
    zipped = list(zip(expression_sequences, expression_origins))

    random.Random(42).shuffle(zipped)

    expression_sequences, expression_origins = zip(*zipped)
            
    
    for i in tqdm(range(math.ceil(len(expression_sequences)/batch_size))):
        # print(i)
        batched_origins = expression_origins[i*batch_size:(i+1)*batch_size]
        batch = expression_sequences[i*batch_size:(i+1)*batch_size]
        batch = nn.utils.rnn.pad_sequence([torch.Tensor(seq) for seq in batch], padding_value=-1)
        padding_mask = (batch.permute(1,0,2)==torch.full((batch.shape[-1],),-1)).all(dim=2)
        batches.append(batch.to(device))
        origins_batches.append(batched_origins)
        padding_masks.append(padding_mask.to(device))
    return batches, padding_masks, origins_batches

from torch.cuda.amp import GradScaler

def train_model(model, criterion, optimizer, num_epochs, dataloader, experiment_dir, best_model_path, logger=None):
    scaler = GradScaler()
    
    # Initialize a variable to track the best validation accuracy
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        if logger:
            logger.info(f"Epoch {epoch}/{num_epochs-1}")
        
        for phase in ['train', 'validation']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            accuracies = []

            for inputs, masks in dataloader[phase]:
                if phase == 'train':
                    optimizer.zero_grad(set_to_none=True) 
                    
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        outputs = model(inputs, masks)
                        loss = criterion(outputs, inputs, masks)

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                
                else:
                    with torch.no_grad():
                        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                            outputs = model(inputs, masks)
                            loss = criterion(outputs, inputs, masks)

                running_loss += loss.detach() 
                
                acc = pos_acc(outputs, inputs, masks, non_zero_only=False).detach()
                accuracies.append(acc)
                
            epoch_loss = (running_loss / len(dataloader[phase])).item()
            epoch_acc = torch.stack(accuracies).mean().item()

            msg = f"{phase.capitalize()} - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}"
            if logger:
                logger.info(msg)
            else:
                print(msg)
            
            if phase == 'validation':
                if epoch_acc > best_val_acc:
                    best_val_acc = epoch_acc
                    if logger:
                        logger.info(f"--> New best validation accuracy: {best_val_acc:.4f}. Saving model...")
                    
                    if hasattr(model, '_orig_mod'):
                        state_dict = model._orig_mod.state_dict()
                    else:
                        state_dict = model.state_dict()
                        
                    torch.save(state_dict, best_model_path)
