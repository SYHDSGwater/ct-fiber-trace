// Optional cross-check against the actual VC3D headers. See study/INTEROP.md.
// Takes *local* JSON lines from tools/interop.py. Does not write geometry.
#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <vc/fiber_tracer/FiberJson.hpp>

int main()
{
    using nlohmann::json;
    std::string input;
    std::size_t n = 0, totalVertices = 0, totalControls = 0;
    try {
        while (std::getline(std::cin, input)) {
            const auto record = json::parse(input);
            const auto& doc = record.at("fiber");
            const std::string where = "proposal " + std::to_string(n + 1);
            const auto fiber = vc::fiber_tracer::parseVc3dFiberJson(doc, where);
            const auto indices = vc::fiber_tracer::vc3dControlPointLineIndices(fiber, where);
            const auto wanted = record.at("indices").get<std::vector<std::size_t>>();
            if (indices != wanted || indices.front() != 0 ||
                indices.back() + 1 != fiber.linePoints.size() ||
                doc.at("uuid").get<std::string>() != fiber.uuid ||
                fiber.version != 4 || indices.size() != fiber.controlPoints.size() ||
                fiber.linePoints.size() != doc.at("line_points").size()) {
                throw std::runtime_error("control or geometry mismatch at " + where);
            }
            for (const auto& span : fiber.segmentMetadata) {
                if (!span.is_null()) {
                    throw std::runtime_error("unexpected native metadata at " + where);
                }
            }
            ++n;
            totalVertices += fiber.linePoints.size();
            totalControls += indices.size();
        }
        if (std::cin.bad() || n == 0) {
            throw std::runtime_error("expected a nonempty proposal stream");
        }
        std::cout << "Checked " << n << " proposals, " << totalVertices
                  << " vertices and " << totalControls << " controls.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Stopped at input " << n + 1 << ". " << e.what() << '\n';
        return 1;
    }
}
