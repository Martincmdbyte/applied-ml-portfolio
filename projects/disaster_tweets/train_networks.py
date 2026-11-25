"""Optional GPU experiment: compare TF-IDF, three embedding networks and DistilBERT."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .baseline import prepare, split, pipeline, measures
from portfolio_style import write_json

def main(csv_path, out):
    import tensorflow as tf
    from tensorflow import keras as K
    from transformers import AutoTokenizer, TFAutoModelForSequenceClassification
    import tf_keras as legacy  # Transformers v4 TensorFlow model uses this Keras interface
    L=K.layers
    clean, data_info=prepare(pd.read_csv(csv_path))
    fit,val,holdout=split(clean)
    text_ds={}
    def tf_data(data,labels,batch,shuffle=False):
        ds=tf.data.Dataset.from_tensor_slices((data,tf.constant(labels.to_numpy(),dtype=tf.int32)))
        if shuffle:ds=ds.shuffle(len(labels),seed=100)
        return ds.batch(batch).prefetch(1)
    for role,part in [("fit",fit),("val",val),("holdout",holdout)]:
        text_ds[role]=tf_data(tf.constant(part.text.tolist())[:,None],part.target,64,role=="fit")
    tf.keras.utils.set_random_seed(100)
    vector=L.TextVectorization(max_tokens=12000,output_mode="int",output_sequence_length=64)
    vector.adapt(tf.data.Dataset.from_tensor_slices(fit.text.tolist()).batch(64))
    baseline=pipeline().fit(fit.text,fit.target)
    majority=int(fit.target.mode().iloc[0])
    valid={"majority":measures(val.target,np.full(len(val),majority)),
           "tfidf_logistic":measures(val.target,baseline.predict(val.text))}
    neural={}
    def hidden(name):
        reg=K.regularizers.l2(1.e-4)
        if name=="shallow":return [L.GlobalAveragePooling1D(),L.Dense(16,activation="relu")]
        if name=="dense":return [L.GlobalAveragePooling1D(), L.Dense(64,activation="relu",kernel_regularizer=reg),
                                 L.Dropout(.3), L.Dense(32,activation="relu",kernel_regularizer=reg),
                                 L.Dropout(.3), L.Dense(16,activation="relu",kernel_regularizer=reg)]
        return [L.Bidirectional(L.LSTM(16,return_sequences=True)),L.Bidirectional(L.LSTM(8)),
                L.Dense(16,activation="relu",kernel_regularizer=reg),L.Dropout(.3)]
    for name in ["shallow","dense","bilstm"]:
        tf.keras.utils.set_random_seed(100)
        net=K.Sequential([K.Input(shape=(1,),dtype=tf.string),vector,L.Embedding(12000,64,mask_zero=True),
                          *hidden(name),L.Dense(1,activation="sigmoid")])
        net.compile(optimizer=K.optimizers.Adam(.001),loss="binary_crossentropy",metrics=["accuracy"])
        net.fit(text_ds["fit"],validation_data=text_ds["val"],epochs=8,verbose=2,
                callbacks=[K.callbacks.EarlyStopping(monitor="val_loss",patience=2,restore_best_weights=True)])
        valid[name]=measures(val.target,net.predict(text_ds["val"],verbose=0).ravel()>=.5)
        neural[name]=net
    model_id="distilbert/distilbert-base-uncased"
    tokenizer=AutoTokenizer.from_pretrained(model_id)
    def bert_ds(part,shuffle=False):
        encoded=tokenizer(part.text.tolist(),padding="max_length",truncation=True,max_length=96,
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
        results[name]=measures(holdout.target,net.predict(text_ds["holdout"],verbose=0).ravel()>=.5)
    results["distilbert"]=measures(holdout.target,transformer.predict(bert_ds(holdout),verbose=0).logits.argmax(axis=1))
    write_json(Path(out)/"neural_comparison.json",{"data_audit":data_info,"selected_on_validation":selected,
               "fit_size":len(fit),"validation_size":len(val),"labeled_holdout_size":len(holdout),
               "validation":valid,"labeled_holdout":results})
    print(f"Selected {selected}; labeled-holdout F1: {results[selected]['f1']:.4f}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--csv",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("outputs/nlp_retrain"))
    a=p.parse_args();main(a.csv,a.out)
