// The project's own formatting pass, run after clang-format (see AGENTS.md). It enforces the parts
// of the layout clang-format cannot express:
// - unlabelled class members (leading private data, struct members) at one level; clang-format
//   indents them two levels when access labels are indented
// - column-aligned member declarations in classes and structs (types, then names); clang-format
//   can only align declarations everywhere, including local variables
// - no braces around single-statement bodies, also in if/else chains where another branch needs
//   braces (clang-format keeps the braces on all branches then)
//
// Usage: grphx-format-fixup <file>...

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <print>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{

std::vector<std::string> readLines(std::string const &path)
{
    std::ifstream in(path, std::ios::binary);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line))
        lines.push_back(line);
    return lines;
}

size_t indentOf(std::string const &line)
{
    size_t const first = line.find_first_not_of(' ');
    return first == std::string::npos ? line.size() : first;
}

bool startsWithSpaces(std::string const &line, size_t count)
{
    return line.size() >= count and line.compare(0, count, std::string(count, ' ')) == 0;
}

// Dedents the unlabelled part of the record whose header is at `header`. Returns true if changed.
bool fixRecord(std::vector<std::string> &lines, size_t header)
{
    size_t const indent = indentOf(lines[header]);
    if (header + 1 >= lines.size() or lines[header + 1] != std::string(indent, ' ') + "{")
        return false;

    std::regex const label("^" + std::string(indent + 4, ' ') + "(public|private|protected):\\s*$");
    std::regex const closing("^" + std::string(indent, ' ') + "\\}.*$");

    size_t end = header + 2;
    while (end < lines.size() and not std::regex_match(lines[end], label) and
           not std::regex_match(lines[end], closing))
        ++end;

    bool changed = false;
    for (size_t idx = header + 2; idx != end; ++idx)
    {
        if (not startsWithSpaces(lines[idx], indent + 8))
            continue; // blank lines, preprocessor lines
        lines[idx].erase(0, 4);
        changed = true;
    }
    return changed;
}

// A data member declaration: `type [&*]name [init];  // comment`
struct Declaration
{
    std::string type;
    std::string declarator; // & or * plus the name, initialiser and semicolon
    std::string comment;
};

bool parseDeclaration(std::string const &line, size_t indent, Declaration &out)
{
    static std::regex const pattern(
        R"(^([A-Za-z_][\w:<>, ]*?[\w>])\s+([&*]*[A-Za-z_]\w*\s*(?:\{[^}]*\}|=[^;/]*)?;)\s*(//.*)?$)");
    static std::regex const keyword(R"(^(return|using|friend|typedef|case|goto|delete|throw)\b.*)");

    if (indentOf(line) != indent)
        return false;
    std::string const text = line.substr(indent);
    std::smatch match;
    if (std::regex_match(text, keyword) or not std::regex_match(text, match, pattern))
        return false;
    out = {match[1].str(), match[2].str(), match[3].str()};
    return true;
}

constexpr size_t kColumnLimit = 100;

// Aligns runs of consecutive member declarations at the same indentation inside one record body.
// Trailing comments are aligned too; a comment that would exceed the column limit moves to its own
// line above the declaration. `end` is updated when lines are inserted.
bool alignDeclarations(std::vector<std::string> &lines, size_t begin, size_t &end)
{
    bool changed = false;
    size_t idx = begin;
    while (idx < end)
    {
        size_t const indent = indentOf(lines[idx]);
        std::vector<Declaration> run;
        Declaration declaration;
        while (idx + run.size() < end and
               parseDeclaration(lines[idx + run.size()], indent, declaration))
            run.push_back(declaration);
        if (run.size() < 2)
        {
            ++idx;
            continue;
        }

        size_t typeWidth = 0;
        size_t pointerWidth = 0;
        for (Declaration const &decl : run)
        {
            typeWidth = std::max(typeWidth, decl.type.size());
            pointerWidth = std::max(pointerWidth, decl.declarator.find_first_not_of("&*"));
        }

        std::vector<std::string> code;
        for (Declaration const &decl : run)
        {
            size_t const pointers = decl.declarator.find_first_not_of("&*");
            code.push_back(
                std::string(indent, ' ') + decl.type +
                std::string(typeWidth - decl.type.size() + 1 + pointerWidth - pointers, ' ') +
                decl.declarator);
        }

        // Comments that fit share one column; the others go above their declaration.
        size_t codeWidth = 0;
        for (size_t line = 0; line != run.size(); ++line)
            if (not run[line].comment.empty())
                codeWidth = std::max(codeWidth, code[line].size());
        bool const sharedColumnFits = [&]
        {
            for (size_t line = 0; line != run.size(); ++line)
                if (not run[line].comment.empty() and
                    codeWidth + 1 + run[line].comment.size() > kColumnLimit)
                    return false;
            return true;
        }();

        std::vector<std::string> block;
        for (size_t line = 0; line != run.size(); ++line)
        {
            std::string const &comment = run[line].comment;
            if (comment.empty())
                block.push_back(code[line]);
            else if (sharedColumnFits)
                block.push_back(
                    code[line] + std::string(codeWidth - code[line].size() + 1, ' ') + comment);
            else if (code[line].size() + 1 + comment.size() <= kColumnLimit)
                block.push_back(code[line] + ' ' + comment);
            else
            {
                block.push_back(std::string(indent, ' ') + comment);
                block.push_back(code[line]);
            }
        }

        auto const first = lines.begin() + static_cast<std::ptrdiff_t>(idx);
        auto const last = first + static_cast<std::ptrdiff_t>(run.size());
        if (not std::equal(first, last, block.begin(), block.end()))
        {
            lines.erase(first, last);
            lines.insert(
                lines.begin() + static_cast<std::ptrdiff_t>(idx), block.begin(), block.end());
            end += block.size() - run.size();
            changed = true;
        }
        idx += block.size();
    }
    return changed;
}

// The body of the record whose header is at `header`: [first, last) line indices.
std::pair<size_t, size_t> recordBody(std::vector<std::string> const &lines, size_t header)
{
    size_t const indent = indentOf(lines[header]);
    std::string const closing = std::string(indent, ' ') + "}";
    size_t end = header + 2;
    while (end < lines.size() and lines[end].compare(0, closing.size(), closing) != 0)
        ++end;
    return {header + 2, end};
}

bool isBraceHeader(std::string const &line, size_t indent)
{
    static std::regex const header(R"(^(if|else if|else|for|while)\b.*)");
    static std::regex const closingElse(R"(^\} else\b.*)");
    if (indentOf(line) != indent)
        return false;
    std::string const text = line.substr(indent);
    return std::regex_match(text, header) and not std::regex_match(text, closingElse);
}

// Removes the braces of `{` at `open` when its body is one single-line statement and the block
// belongs to an if/else/for/while. Returns true if changed.
bool removeSingleStatementBraces(std::vector<std::string> &lines, size_t open)
{
    size_t const indent = indentOf(lines[open]);
    std::string const pad(indent, ' ');
    if (lines[open] != pad + "{" or open == 0 or open + 2 >= lines.size())
        return false;
    if (lines[open + 2] != pad + "}")
        return false;

    std::string const &statement = lines[open + 1];
    if (indentOf(statement) != indent + 4 or statement.back() != ';' or
        statement.find("//", indent + 4) == indent + 4)
        return false;

    size_t header = open - 1; // skip continuation lines of the condition
    while (header > 0 and indentOf(lines[header]) > indent)
        --header;
    if (not isBraceHeader(lines[header], indent))
        return false;

    lines.erase(lines.begin() + static_cast<std::ptrdiff_t>(open + 2));
    lines.erase(lines.begin() + static_cast<std::ptrdiff_t>(open));
    return true;
}

bool fixFile(std::string const &path)
{
    std::vector<std::string> lines = readLines(path);
    std::regex const recordHeader("^\\s*(class|struct|union)\\s+[A-Za-z_]\\w*[^;]*$");

    bool changed = false;
    for (size_t idx = 0; idx < lines.size(); ++idx)
        if (std::regex_match(lines[idx], recordHeader))
            changed = fixRecord(lines, idx) or changed;

    for (size_t idx = 0; idx < lines.size(); ++idx)
        if (removeSingleStatementBraces(lines, idx))
            changed = true;

    for (size_t idx = 0; idx < lines.size(); ++idx)
    {
        if (not std::regex_match(lines[idx], recordHeader) or idx + 1 >= lines.size() or
            lines[idx + 1] != std::string(indentOf(lines[idx]), ' ') + "{")
            continue;
        auto [begin, end] = recordBody(lines, idx);
        changed = alignDeclarations(lines, begin, end) or changed;
    }
    if (not changed)
        return false;

    std::ofstream out(path, std::ios::binary);
    for (std::string const &line : lines)
        out << line << '\n';
    return true;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::println(stderr, "Usage: grphx-format-fixup <file>...");
        return 1;
    }

    size_t fixed = 0;
    for (int idx = 1; idx < argc; ++idx)
        fixed += fixFile(argv[idx]) ? 1 : 0;
    std::println("format fix-up: adjusted {} of {} files", fixed, argc - 1);
}
