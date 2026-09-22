import tensorflow as tf
from tensorflow.keras import layers, regularizers
from tensorflow.keras.models import Model
from paderborn_config import WINDOW_SIZE, NUM_CLASSES, D_MODEL, NUM_HEADS, FF_DIM, TRANS_LAYERS

L2_REG = 1e-4

def residual_block(x, filters, kernel_size=3, stride=1, dilation=1):
    shortcut = x
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv1D(filters, kernel_size, strides=stride, dilation_rate=dilation, padding='same', use_bias=False, kernel_initializer='he_normal')(x)
    
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.1)(x)
    x = layers.Conv1D(filters, kernel_size, padding='same', use_bias=False, kernel_initializer='he_normal')(x)
    
    if shortcut.shape[-1] != filters or stride != 1:
        shortcut = layers.Conv1D(filters, 1, strides=stride, padding='same', use_bias=False)(shortcut)
        
    return layers.Add()([x, shortcut])

def transformer_encoder_block(x, d_model, num_heads, ff_dim, dropout=0.1):
    attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout)(x, x)
    x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
    
    ffn = layers.Dense(ff_dim, activation='gelu')(x)
    ffn = layers.Dropout(dropout)(ffn)
    ffn = layers.Dense(d_model)(ffn)
    x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)
    return x

def build_paderborn_model(n_stat_feats=24):
    # Gałąź wibracyjna (ResNet + Transformer)
    vib_in = layers.Input(shape=(WINDOW_SIZE, 1), name="vibration")
    
    x = layers.Conv1D(32, kernel_size=15, strides=2, padding='same', use_bias=False, kernel_initializer='he_normal')(vib_in)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    # ResNet Stages
    x = residual_block(x, 32, kernel_size=3)
    x = residual_block(x, 32, kernel_size=3, dilation=2)
    x = layers.MaxPooling1D(2)(x)
    
    x = residual_block(x, 64, kernel_size=3)
    x = residual_block(x, 64, kernel_size=3, dilation=2)
    x = layers.MaxPooling1D(2)(x)
    
    x = residual_block(x, D_MODEL, kernel_size=3)
    x = residual_block(x, D_MODEL, kernel_size=3, dilation=2)
    x = layers.MaxPooling1D(2)(x)
    
    # Transformer Encoder
    seq_len = x.shape[1]
    pos_embed = layers.Embedding(input_dim=seq_len, output_dim=D_MODEL)(tf.range(start=0, limit=seq_len, delta=1))
    x = x + pos_embed
    
    for _ in range(TRANS_LAYERS):
        x = transformer_encoder_block(x, d_model=D_MODEL, num_heads=NUM_HEADS, ff_dim=FF_DIM, dropout=0.1)
        
    x_gap = layers.GlobalAveragePooling1D()(x)
    x_gmp = layers.GlobalMaxPooling1D()(x)
    vib_out = layers.Concatenate()([x_gap, x_gmp]) # (128,)
    
    # Gałąź cech statystycznych (MLP)
    feat_in = layers.Input(shape=(n_stat_feats,), name="features")
    f = layers.Dense(64, activation='gelu')(feat_in)
    f = layers.BatchNormalization()(f)
    f = layers.Dropout(0.2)(f)
    f = layers.Dense(32, activation='gelu')(f)
    
    # Gałąź prędkości (RPM)
    rpm_in = layers.Input(shape=(1,), name="rpm")
    r = layers.Dense(16, activation='relu')(rpm_in)
    r = layers.Dense(8, activation='relu')(r)
    
    # Połączenie wszystkich gałęzi (Multi-modal Fusion)
    z = layers.Concatenate()([vib_out, f, r])
    z = layers.Dense(128, activation='gelu', kernel_regularizer=regularizers.l2(L2_REG))(z)
    z = layers.BatchNormalization()(z)
    z = layers.Dropout(0.4)(z)
    z = layers.Dense(64, activation='gelu')(z)
    
    out = layers.Dense(NUM_CLASSES, activation='softmax')(z)
    
    model = Model(inputs=[vib_in, feat_in, rpm_in], outputs=out, name="ResNet_Transformer_Paderborn")
    
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model