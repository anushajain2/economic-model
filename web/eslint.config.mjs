import next from "typescript-eslint";

/** Numbers on a page must be traceable, so components show them only through <Num>. */
const tracedNumbers = {
  meta: { type: "problem", schema: [], messages: { number: "Show numbers with <Num>, so they open the trace panel." } },
  create(context) {
    const direct = /^(?:format|formatNumber|toFixed|toLocaleString|toPrecision)$/;
    return {
      JSXText(node) {
        if (/\d/.test(node.value)) context.report({ node, messageId: "number" });
      },
      "JSXElement > JSXExpressionContainer, JSXFragment > JSXExpressionContainer"(node) {
        const { expression } = node;
        const called = expression.type === "CallExpression" ? expression.callee : null;
        const name = called?.type === "MemberExpression" ? called.property.name : called?.name;
        const literal = expression.type === "Literal" && typeof expression.value === "number";
        if (literal || (name && direct.test(name))) context.report({ node, messageId: "number" });
      },
    };
  },
};

export default next.config(
  { ignores: [".next/**", "out/**", "public/**", "next-env.d.ts", "node_modules/**", "test-results/**"] },
  ...next.configs.strict,
  {
    files: ["**/*.{ts,tsx}"],
    rules: {
      "@typescript-eslint/no-non-null-assertion": "off",
      "no-console": "error",
    },
  },
  {
    files: ["app/**/*.tsx", "components/**/*.tsx"],
    ignores: ["components/Num.tsx"],
    plugins: { ripple: { rules: { "traced-numbers": tracedNumbers } } },
    rules: { "ripple/traced-numbers": "error" },
  },
);
