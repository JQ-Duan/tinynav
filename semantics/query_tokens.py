"""Offline SigLIP query tokenizer. Pipe its output to tinynav_semantic_query."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", help="SigLIP tokenizer JSON")
    parser.add_argument("text", help="Search phrase")
    args = parser.parse_args()
    from tokenizers import Tokenizer
    model = Tokenizer.from_file(args.tokenizer)
    pad = model.token_to_id("[PAD]")
    print(0 if pad is None else pad, *model.encode(args.text).ids)


if __name__ == "__main__":
    main()
