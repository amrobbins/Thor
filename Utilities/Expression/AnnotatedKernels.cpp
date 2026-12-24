#include "Utilities/Expression/AnnotatedKernels.h"

#include "Utilities/Expression/DirectConvSourceText.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace ThorImplementation {
namespace {

using KernelStitcher::KernelParameter;
using KernelStitcher::KernelSource;

const std::string kFunction = "__global__ void ";

// The place after the bracket that closes the one at `open`. Comments' brackets are not the text's.
size_t afterClosing(const std::string& text, size_t open) {
    const char opens = text[open], closes = opens == '(' ? ')' : '}';
    int depth = 0;
    for (size_t at = open; at < text.size(); ++at) {
        if (text.compare(at, 2, "//") == 0) {
            at = text.find('\n', at);
            if (at == std::string::npos) break;
        } else if (text[at] == opens) {
            ++depth;
        } else if (text[at] == closes && --depth == 0) {
            return at + 1;
        }
    }
    throw std::invalid_argument("Annotated kernels: a bracket is not closed.");
}

// The text without the lines that are comments: they are for its reader, and the compiler's source is a cache's key.
std::string withoutComments(const std::string& text) {
    std::string out;
    size_t at = 0;
    while (at < text.size()) {
        const size_t end = std::min(text.find('\n', at), text.size() - 1) + 1;
        const size_t first = text.find_first_not_of(' ', at);
        if (first == std::string::npos || text.compare(first, 2, "//") != 0) out += text.substr(at, end - at);
        at = end;
    }
    return out;
}

// The text without its line breaks and what is around it, one space where it has several.
std::string trimmed(const std::string& text) {
    std::string out;
    for (const char c : text) {
        const bool space = std::isspace(static_cast<unsigned char>(c)) != 0;
        if (!space) out += c;
        if (space && !out.empty() && out.back() != ' ') out += ' ';
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

// The comma that ends the declaration at `at`, or the list's end: not one between a type's own <>.
size_t endOfDeclaration(const std::string& list, size_t at) {
    int depth = 0;
    for (; at < list.size(); ++at) {
        if (list[at] == '<') ++depth;
        if (list[at] == '>') --depth;
        if (list[at] == ',' && depth == 0) break;
    }
    return at;
}

// A list's "type name" pairs.
std::vector<KernelParameter> declarations(const std::string& list) {
    std::vector<KernelParameter> out;
    size_t at = 0;
    while (at < list.size()) {
        const size_t comma = endOfDeclaration(list, at);
        const std::string one = trimmed(list.substr(at, comma - at));
        const size_t space = one.rfind(' ');
        if (space == std::string::npos) throw std::invalid_argument("Annotated kernels: not a type and a name: " + one);
        out.push_back({one.substr(0, space), one.substr(space + 1), {}});
        at = comma + 1;
    }
    return out;
}

// The members of the struct a parameter by value is of, where the text without its comments has the struct: "type name;" lines.
std::vector<KernelParameter> membersOf(const std::string& prelude, const std::string& type) {
    const size_t space = type.rfind(' ');
    const std::string opens = "struct " + (space == std::string::npos ? type : type.substr(space + 1)) + " {\n";
    const size_t at = prelude.find(opens);
    if (at == std::string::npos) return {};
    std::string list;
    const std::string body = prelude.substr(at + opens.size(), prelude.find("};", at) - at - opens.size());
    for (size_t line = 0; line < body.size();) {
        const size_t end = std::min(body.find('\n', line), body.size()), closes = body.find(';', line);
        if (closes < end) list += (list.empty() ? "" : ",") + body.substr(line, closes - line);
        line = end + 1;
    }
    return declarations(list);
}

struct Found {
    size_t begin = 0, end = 0;  // the kernel's text, its template line included
    std::string name, template_parameters, attributes, parameters, body;
};

// The first kernel of the text from `from`; an end of 0 where there is none.
Found nextKernel(const std::string& text, size_t from) {
    Found found;
    size_t function = text.find("\n" + kFunction, from);
    if (function == std::string::npos) return found;
    ++function;
    found.begin = function;
    const size_t line_before = text.rfind('\n', function - 2) + 1;
    const std::string before = text.substr(line_before, function - 1 - line_before), opens = "template <";
    if (before.compare(0, opens.size(), opens) == 0 && before.back() == '>') {
        found.begin = line_before;
        found.template_parameters = before.substr(opens.size(), before.size() - opens.size() - 1);
    }
    // [attributes(...)] name(parameters) {body}
    size_t at = function + kFunction.size();
    size_t open = text.find('(', at), close = afterClosing(text, open);
    if (text.compare(at, 2, "__") == 0) {
        found.attributes = text.substr(at, close - at);
        at = text.find_first_not_of(' ', close);
        open = text.find('(', at);
        close = afterClosing(text, open);
    }
    found.name = trimmed(text.substr(at, open - at));
    found.parameters = text.substr(open + 1, close - open - 2);
    const size_t body = text.find('{', close);
    found.end = afterClosing(text, body);
    found.body = text.substr(body + 2, found.end - body - 3);  // from the line after the brace
    return found;
}

}  // namespace

KernelSource annotatedKernel(const std::string& text, const std::string& name, const std::vector<std::string>& template_arguments) {
    KernelSource kernel;
    std::string arguments;
    size_t at = 0;
    for (Found found = nextKernel(text, at); found.end != 0; found = nextKernel(text, at)) {
        kernel.prelude += text.substr(at, found.begin - at);
        at = found.end;
        if (found.name != name) continue;
        const std::vector<KernelParameter> takes = declarations(found.template_parameters);
        if (takes.size() != template_arguments.size())
            throw std::invalid_argument("Annotated kernels: " + name + " takes " + std::to_string(takes.size()) + " template arguments.");
        kernel.attributes = found.attributes;
        kernel.parameters = declarations(found.parameters);
        kernel.body = found.body;
        for (const KernelParameter& parameter : kernel.parameters)
            kernel.separate_memory = kernel.separate_memory || parameter.type.find("__restrict__") != std::string::npos;
        for (size_t a = 0; a < takes.size(); ++a)
            arguments += takes[a].type == "typename" ? "using " + takes[a].name + " = " + template_arguments[a] + ";\n"
                                                     : "constexpr " + takes[a].type + " " + takes[a].name + " = " + template_arguments[a] + ";\n";
    }
    if (kernel.body.empty()) throw std::invalid_argument("Annotated kernels: no kernel " + name + ".");
    kernel.prelude = withoutComments(kernel.prelude + text.substr(at));
    for (KernelParameter& parameter : kernel.parameters) parameter.members = membersOf(kernel.prelude, parameter.type);
    // The arguments after all that the file has: its templates have parameters of the same names.
    kernel.prelude += "\n" + arguments + "\n";
    return kernel;
}

std::string standaloneSource(const KernelSource& kernel, const std::string& name, const std::vector<DataType>& formats) {
    std::string parameters;
    for (const KernelParameter& parameter : kernel.parameters) parameters += (parameters.empty() ? "" : ", ") + parameter.type + " " + parameter.name;
    return DirectConvText::formatIncludes(formats) + "\n" + kernel.prelude + "extern \"C\" __global__\nvoid " + kernel.attributes + " " + name + "(" + parameters + ") {\n" +
           kernel.body + "}\n";
}

}  // namespace ThorImplementation
