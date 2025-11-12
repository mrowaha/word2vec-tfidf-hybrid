from nfcorpus.args import Args, PreprocessArgs, DocumentsArgs
from nfcorpus.dataset import (
    load_dataset,
    preprocess_query_and_document,
    extract_documents,
    generate_idfs,
    extract_queries
)

def preprocess(preprocess_args: PreprocessArgs) -> None:
    df_nfcorpus = load_dataset(preprocess_args.input_dataset)
    print("Loaded nfcorpus dataset. Preprocessing query and document columns...")
    preprocess_query_and_document(df_nfcorpus, "tf-idf")
    print("Preprocessed query and document columns successfully.")
    df_nfcorpus.to_csv(preprocess_args.output_dataset, index=False)
    print("Preprocessed nfcorpus dataset successfully saved.")

def process_documents(documents_args: DocumentsArgs) -> None:
    df_nfcorpus = load_dataset(documents_args.input_dataset)
    df_queries = extract_queries(df_nfcorpus)
    df_queries.to_csv(documents_args.input_dataset.parent / 'nf_corpus_queries.csv', index=False)

    df_documents = extract_documents(df_nfcorpus)
    df_documents.to_csv(documents_args.input_dataset.parent / 'nf_corpus_documents.csv', index=False)
    idf_df = generate_idfs(df_documents)
    idf_df.to_csv(documents_args.input_dataset.parent / "nfcorpus_idf.csv", index=False)

def main(args:Args) -> None:
    match args.mode:
        case "preprocess":
            assert args.preprocess_args is not None
            preprocess(args.preprocess_args)
        case "documents":
            assert args.documents_args is not None
            process_documents(args.documents_args)

if __name__ == "__main__":
    main(Args.parse())