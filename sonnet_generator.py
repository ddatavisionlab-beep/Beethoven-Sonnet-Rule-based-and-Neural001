import argparse
import os
import random
from datetime import datetime
from typing import List, Dict, Optional


class RuleBasedSonnetGenerator:
    """Generate a Beethoven-themed sonnet using a fixed rhyme scheme.

    Produces 14 lines with rhyme scheme like "ABAB CDCD EFEF GG" by ensuring
    lines sharing the same letter end with the same rhyme word.
    """

    def __init__(self, theme: str = "Бетховен", seed: Optional[int] = None) -> None:
        self.theme = theme
        if seed is not None:
            random.seed(seed)

        # A pool of strong, theme-appropriate ending words to enforce rhyme.
        self.rhyme_word_pool: List[str] = [
            "аккорд",
            "мотив",
            "порыв",
            "свет",
            "ответ",
            "рассвет",
            "завет",
            "полёт",
            "рок",
            "огонь",
            "тишина",
            "шторм",
            "покой",
            "гром",
            "звон",
            "след",
        ]

        # Building blocks to compose lines; final word is injected last for rhyme.
        self.prefixes: List[str] = [
            "В тиши веков",
            "Сквозь грозы дней",
            "Под сводом лет",
            "В огне страстей",
            "Над бездной снов",
            "В дыхании бурь",
            "Как сталь и шёлк",
            "В суровый час",
            "В сиянье дум",
            "Сквозь камень слов",
        ]
        self.middles: List[str] = [
            "твоя мелодия живёт",
            "встаёт высокий дух",
            "зовёт к свободе нас",
            "горит неугасимый свет",
            "встречает нас порыв",
            "вулкан смолчавших дум",
            "тревожит сон сердец",
            "скрепляет боль и гром",
            "крушит земной покой",
            "венчает шаг времён",
        ]

    def _parse_scheme(self, scheme: str) -> List[str]:
        letters: List[str] = []
        for token in scheme.split():
            for ch in token:
                if ch.isalpha():
                    letters.append(ch.upper())
        if len(letters) != 14:
            raise ValueError(
                f"Rhyme scheme must define exactly 14 letters; got {len(letters)}"
            )
        return letters

    def _select_rhyme_map(self, letters: List[str]) -> Dict[str, str]:
        unique_letters: List[str] = []
        for ltr in letters:
            if ltr not in unique_letters:
                unique_letters.append(ltr)

        pool = self.rhyme_word_pool.copy()
        random.shuffle(pool)
        if len(unique_letters) > len(pool):
            # If scheme requires more unique rhymes than pool, extend pool by reusing with slight variation
            while len(pool) < len(unique_letters):
                pool.extend([w + "-1", w + "-2"] for w in self.rhyme_word_pool)
            pool = [w if isinstance(w, str) else random.choice(w) for w in pool]

        rhyme_map: Dict[str, str] = {}
        for ltr in unique_letters:
            candidate = pool.pop()
            # Clean potential suffix artifacts from extension logic
            rhyme_map[ltr] = candidate.replace("-1", "").replace("-2", "")
        return rhyme_map

    def _compose_line(self, rhyme_word: str) -> str:
        prefix = random.choice(self.prefixes)
        middle = random.choice(self.middles)

        # Occasionally insert the theme explicitly to keep subject present
        inject_theme = random.random() < 0.35
        if inject_theme:
            # Place the theme either at start or woven into the middle clause
            if random.random() < 0.5:
                prefix = f"О, {self.theme}, {prefix.lower()}"
            else:
                middle = f"{middle}, {self.theme.lower()} близок нам"

        # End with a dash to set up the rhyme word as the final anchor
        line = f"{prefix} {middle} — {rhyme_word}"
        return line

    def generate(self, scheme: str = "ABAB CDCD EFEF GG") -> List[str]:
        letters = self._parse_scheme(scheme)
        rhyme_map = self._select_rhyme_map(letters)
        lines: List[str] = []
        for ltr in letters:
            last_word = rhyme_map[ltr]
            line = self._compose_line(last_word)
            lines.append(line)
        return lines


class NeuralSonnetGenerator:
    """Generate a sonnet using a Russian GPT model from Hugging Face.

    Defaults to a small ruGPT model for wider availability. Larger models may
    produce better poetry but require more resources.
    """

    def __init__(self, model_name: str = "sberbank-ai/rugpt3small_based_on_gpt2") -> None:
        self.model_name = model_name

    def _load_pipeline(self):
        try:
            import torch  # type: ignore
            from transformers import pipeline  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Не удалось импортировать зависимости. Установите 'torch' и 'transformers'."
            ) from exc

        device = 0 if torch.cuda.is_available() else -1
        text_gen = pipeline(
            task="text-generation",
            model=self.model_name,
            tokenizer=self.model_name,
            device=device,
        )
        return text_gen

    def generate(
        self,
        theme: str = "Бетховен",
        max_new_tokens: int = 280,
        temperature: float = 0.9,
        top_p: float = 0.95,
        top_k: int = 50,
        seed: Optional[int] = None,
    ) -> List[str]:
        if seed is not None:
            random.seed(seed)
            try:
                import torch  # type: ignore

                torch.manual_seed(seed)
            except Exception:
                pass

        generator = self._load_pipeline()

        prompt = (
            "Напиши сонет из 14 строк на русском языке.\n"
            f"Тема: {theme}.\n"
            "Структура: три катрена и заключительное двустишие.\n"
            "Старайся выдерживать рифмовку ABAB CDCD EFEF GG без пометок.\n"
            "Избегай заголовков и лишних пояснений.\n\n"
        )

        outputs = generator(
            prompt,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.1,
            eos_token_id=None,
            pad_token_id=generator.tokenizer.eos_token_id,
            num_return_sequences=1,
        )
        text: str = outputs[0]["generated_text"]

        # Strip the prompt prefix if present
        if text.startswith(prompt):
            text = text[len(prompt) :]

        raw_lines = [ln.strip() for ln in text.splitlines()]
        # Filter out empty lines and metadata-like lines
        candidate_lines = [ln for ln in raw_lines if ln and len(ln) > 1]

        # Keep first 14 non-empty lines; if fewer, try splitting on punctuation
        lines = candidate_lines[:14]
        if len(lines) < 14:
            fallback = " ".join(candidate_lines)
            chunks = [p.strip() for p in fallback.replace("\n", " ").split(".") if p.strip()]
            for ch in chunks:
                if len(lines) >= 14:
                    break
                lines.append(ch)

        # Ensure exactly 14 lines; if still short, pad with simple thematic lines
        while len(lines) < 14:
            lines.append(f"Музыка и судьба — {theme.lower()}")

        return lines[:14]


def save_sonnet(lines: List[str], output_dir: str, method: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"sonnet_{method}_{timestamp}.txt"
    path = os.path.join(output_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Сонет о Бетховене: правило- и нейро-генерация"
    )
    parser.add_argument(
        "--method",
        choices=["rule", "neural", "both"],
        default="both",
        help="Способ генерации",
    )
    parser.add_argument(
        "--theme",
        type=str,
        default="Бетховен",
        help="Тема сонета (по умолчанию: Бетховен)",
    )
    parser.add_argument(
        "--scheme",
        type=str,
        default="ABAB CDCD EFEF GG",
        help="Рифмовка для правила (14 букв, напр. 'ABAB CDCD EFEF GG')",
    )
    parser.add_argument("--seed", type=int, default=None, help="Сид генератора случайностей")
    parser.add_argument(
        "--model",
        type=str,
        default="sberbank-ai/rugpt3small_based_on_gpt2",
        help="Hugging Face модель для нейросетевого варианта",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=280,
        help="Максимум новых токенов для нейрогенерации",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Каталог для сохранения результатов (если указан)",
    )

    args = parser.parse_args()

    outputs: Dict[str, List[str]] = {}

    if args.method in ("rule", "both"):
        rule_gen = RuleBasedSonnetGenerator(theme=args.theme, seed=args.seed)
        rule_lines = rule_gen.generate(scheme=args.scheme)
        outputs["rule"] = rule_lines

    if args.method in ("neural", "both"):
        neural_gen = NeuralSonnetGenerator(model_name=args.model)
        try:
            neural_lines = neural_gen.generate(
                theme=args.theme,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
            )
        except Exception as exc:
            neural_lines = [
                "Не удалось запустить нейросетевую генерацию. Установите зависимости:",
                "pip install torch transformers",
                f"Ошибка: {exc}",
            ] + RuleBasedSonnetGenerator(theme=args.theme, seed=args.seed).generate()
        outputs["neural"] = neural_lines

    # Print to console
    if "rule" in outputs:
        print("=== Сонет (правила) ===")
        print("\n".join(outputs["rule"]))
        print()

    if "neural" in outputs:
        print("=== Сонет (нейросеть) ===")
        print("\n".join(outputs["neural"]))

    # Save to files if requested
    if args.save_dir:
        for method, lines in outputs.items():
            path = save_sonnet(lines, args.save_dir, method)
            print(f"Сохранено: {path}")


if __name__ == "__main__":
    main()


