"""Optional GPU experiment: compare TF-IDF, three embedding networks and DistilBERT."""
from pathlib import Path
import numpy as np
import pandas as pd
from .baseline import prepare, split, pipeline, measures
from portfolio_style import write_json

# Set this to the labeled train.csv from the competition.
MESSAGE_CSV = Path("data/raw/disaster_tweets/train.csv")
OUTPUT_FOLDER = Path("outputs/nlp_retrain")

def main(csv_path, out):
    import tensorflow as tf
    from tensorflow import keras as K
    from transformers import AutoTokenizer, TFAutoModelForSequenceClassification
    import tf_keras as legacy  # Transformers v4 TensorFlow model uses this Keras interface
    layers = K.layers
    clean, data_info=prepare(pd.read_csv(csv_path))
    fit,val,holdout=split(clean)

    def tf_data(data,labels,batch,shuffle=False):
        ds=tf.data.Dataset.from_tensor_slices((data,tf.constant(labels.to_numpy(),dtype=tf.int32)))
        if shuffle:
            ds = ds.shuffle(len(labels), seed=100)
        return ds.batch(batch).prefetch(1)
    tf.keras.utils.set_random_seed(100)
    fit_text = tf.constant(fit.text.tolist())[:, None]
    val_text = tf.constant(val.text.tolist())[:, None]
    holdout_text = tf.constant(holdout.text.tolist())[:, None]
    fit_ds = tf_data(fit_text, fit.target, 64, shuffle=True)
    val_ds = tf_data(val_text, val.target, 64)
    holdout_ds = tf_data(holdout_text, holdout.target, 64)

    vector=layers.TextVectorization(max_tokens=12000,output_mode="int",output_sequence_length=64)
    vector.adapt(tf.data.Dataset.from_tensor_slices(fit.text.tolist()).batch(64))
    baseline=pipeline().fit(fit.text,fit.target)
    majority=int(fit.target.mode().iloc[0])
    valid={"majority":measures(val.target,np.full(len(val),majority)),
           "tfidf_logistic":measures(val.target,baseline.predict(val.text))}
    neural={}
    def hidden(name):
        reg=K.regularizers.l2(1.e-4)
        if name == "shallow":
            return [layers.GlobalAveragePooling1D(), layers.Dense(16, activation="relu")]
        if name == "dense":
            return [layers.GlobalAveragePooling1D(), layers.Dense(64,activation="relu",kernel_regularizer=reg),
                                 layers.Dropout(.3), layers.Dense(32,activation="relu",kernel_regularizer=reg),
                                 layers.Dropout(.3), layers.Dense(16,activation="relu",kernel_regularizer=reg)]
        return [layers.Bidirectional(layers.LSTM(16,return_sequences=True)),layers.Bidirectional(layers.LSTM(8)),
                layers.Dense(16,activation="relu",kernel_regularizer=reg),layers.Dropout(.3)]
    for name in ["shallow","dense","bilstm"]:
        tf.keras.utils.set_random_seed(100)
        net=K.Sequential([K.Input(shape=(1,),dtype=tf.string),vector,layers.Embedding(12000,64,mask_zero=True),
                          *hidden(name),layers.Dense(1,activation="sigmoid")])
        net.compile(optimizer=K.optimizers.Adam(.001),loss="binary_crossentropy",metrics=["accuracy"])
        net.fit(fit_ds,validation_data=val_ds,epochs=8,verbose=2,
                callbacks=[K.callbacks.EarlyStopping(monitor="val_loss",patience=2,restore_best_weights=True)])
        valid[name]=measures(val.target,net.predict(val_ds,verbose=0).ravel()>=.5)
        neural[name]=net
    model_id="distilbert/distilbert-base-uncased"
    tokenizer=AutoTokenizer.from_pretrained(model_id)
    def bert_ds(part,shuffle=False):
        encoded = tokenizer(part.text.tolist(),padding="max_length",truncation=True,max_length=96,
                          return_tensors="tf")
        return tf_data(dict(encoded),part.target,16,shuffle)
    tf.keras.utils.set_random_seed(100)
    transformer=TFAutoModelForSequenceClassification.from_pretrained(model_id,num_labels=2,use_safetensors=False)
    transformer.compile(optimizer=legacy.optimizers.Adam(3.e-5),
                        loss=legacy.losses.SparseCategoricalCrossentropy(from_logits=True),
                        metrics=[legacy.metrics.SparseCategoricalAccuracy(name="accuracy")])
    val_encoded=bert_ds(val)
    transformer.fit(bert_ds(fit,True),validation_data=val_encoded,epochs=2,verbose=2,
                    callbacks=[legacy.callbacks.EarlyStopping(monitor="val_loss",patience=1,restore_best_weights=True)])
    valid["distilbert"]=measures(val.target,transformer.predict(val_encoded,verbose=0).logits.argmax(axis=1))
    selected=max(valid,key=lambda name:valid[name]["f1"])
    results={"majority":measures(holdout.target,np.full(len(holdout),majority)),
             "tfidf_logistic":measures(holdout.target,baseline.predict(holdout.text))}
    for name,net in neural.items():
        results[name]=measures(holdout.target,net.predict(holdout_ds,verbose=0).ravel()>=.5)
    results["distilbert"]=measures(holdout.target,transformer.predict(bert_ds(holdout),verbose=0).logits.argmax(axis=1))
    write_json(Path(out)/"neural_comparison.json",{"data_audit":data_info,"selected_on_validation":selected,
               "fit_size":len(fit),"validation_size":len(val),"labeled_holdout_size":len(holdout),
               "validation":valid,"labeled_holdout":results})
    print(f"Selected {selected}; labeled-holdout F1: {results[selected]['f1']:.4f}")

if __name__ == "__main__":
    main(MESSAGE_CSV, OUTPUT_FOLDER)
