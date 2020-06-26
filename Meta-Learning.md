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

