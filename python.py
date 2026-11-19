import pandas as pd
files = ['multimodal_train.tsv', 'multimodal_validate.tsv', 'multimodal_test_public.tsv']
for f in files:
    df = pd.read_csv('dataset/' + f, sep='\t')
    print('\nDataset:', f)
    print('Total rows:', len(df))
    print('Label distribution:')
    print(df['2_way_label'].value_counts(dropna=False).sort_index())
    print('Missing titles:', df['title'].isna().sum())
    print('Missing image URLs:', df['image_url'].isna().sum())

exit()