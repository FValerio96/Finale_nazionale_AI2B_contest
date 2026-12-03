def main() -> None:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="DOMINO AI · Emilia-Romagna")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Prepara e verifica i dati regionali")
    prepare.add_argument("--data-dir", type=Path, default=Path("data"))
    prepare.add_argument("--download", action="store_true", help="Scarica gli input OSM e Copernicus mancanti")
    exposure = commands.add_parser("exposure", help="Calcola l’esposizione osservata dagli snapshot EMS")
    exposure.add_argument("--data-dir", type=Path, default=Path("data"))
    graph = commands.add_parser("graph", help="Calcola le dipendenze elettriche candidate")
    graph.add_argument("--data-dir", type=Path, default=Path("data"))
    model = commands.add_parser("prepare-model", help="Scarica una volta i pesi pubblici Qwen per l’inferenza offline")
    model.add_argument("--data-dir", type=Path, default=Path("data"))
    benchmark = commands.add_parser("benchmark", help="Misura la generazione CPU e stima il costo operativo")
    benchmark.add_argument("--data-dir", type=Path, default=Path("data"))
    benchmark.add_argument("--samples", type=int, default=6, help="Numero di richieste a modello caldo")
    benchmark.add_argument("--eur-per-hour", type=float, default=0.10, help="Costo orario ipotizzato per replica CPU")
    args = parser.parse_args()

    try:
        if args.command == "prepare":
            from .prepare import prepare_region

            output = prepare_region(args.data_dir, download=args.download)
        elif args.command == "exposure":
            from .exposure import prepare_exposure

            output = prepare_exposure(args.data_dir)
        elif args.command == "graph":
            from .domino import prepare_graph

            output = prepare_graph(args.data_dir)
        elif args.command == "prepare-model":
            from huggingface_hub import snapshot_download

            from .local_llm import DEFAULT_MODEL, DEFAULT_MODEL_PATH, MODEL_REVISION

            model_path = args.data_dir / "models" / DEFAULT_MODEL_PATH.name
            snapshot_download(
                DEFAULT_MODEL, revision=MODEL_REVISION, local_dir=model_path,
                allow_patterns=["*.json", "*.safetensors", "merges.txt", "LICENSE"],
            )
            output = model_path
        else:
            from .benchmark import benchmark as run_benchmark

            output = run_benchmark(args.data_dir, samples=args.samples, eur_per_hour=args.eur_per_hour)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Elaborazione interrotta. {error}\n")
    print(output)


if __name__ == "__main__":
    main()
