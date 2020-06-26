## Using a MetaDataset

Create a standard `GlueDataset` from transformers:
```
data_args = DataTrainingArguments(task_name = 'MNLI', data_dir = /path/to/mnli)
tokenizer = AutoTokenizer.from_pretrained('albert-base-v2)
dataset = GlueDataset(data_args, tokenizer)
```
And then wrap inside `MetaDataset` class.
```
from fluence.meta import MetaDataset
metadataset = MetaDataset(dataset)
```
Now it will return a python dict containing samples from all the classes (suitable for few shot learning tasks).
Note that it does not require any non default `collate_fn`. This works with default pytorch's `default_fn`. Simply
iterate and feed it into the model. Here's how:
```
dataloader = DataLoader(meta_dataset, batch_size=8, drop_last=True)
loss = 0.
for idx, sample in enumerate(next(iter(dataloader))): # where max range of idx is no. of classes
    loss += model(**sample)[0]
```

